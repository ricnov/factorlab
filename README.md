# FactorLab

**FactorLab** is an institutional-grade, leakage-free Python quantitative research, portfolio optimization, and event-driven backtesting library for multi-asset (equities, ETFs, macro/rates, FX) and digital-asset markets.

Built around a strict scikit-learn-style `fit()` / `transform()` pipeline contract, FactorLab enforces causal separation between parameter estimation and out-of-sample execution across both single-asset (`DatetimeIndex`) and cross-sectional panel (`MultiIndex[date, ticker]`) datasets.

---

## Table of Contents

1. [Design Philosophy & Causal Guarantees](#1-design-philosophy--causal-guarantees)
2. [End-to-End Architecture](#2-end-to-end-architecture)
3. [Installation](#3-installation)
4. [Data Model & Panel Conventions](#4-data-model--panel-conventions)
5. [Module-by-Module Reference](#5-module-by-module-reference)
   - [5.1 Core Pipeline, Stateful Wrappers & Universe Filtering](#51-core-pipeline-stateful-wrappers--universe-filtering)
   - [5.2 Feature Engineering & Mathematical Transforms](#52-feature-engineering--mathematical-transforms)
   - [5.3 Alpha Factor Library & Tear-Sheet Analytics](#53-alpha-factor-library--tear-sheet-analytics)
   - [5.4 Targets, Triple-Barrier Labels & Return Estimators](#54-targets-triple-barrier-labels--return-estimators)
   - [5.5 Signal Construction & Antonacci Dual Momentum](#55-signal-construction--antonacci-dual-momentum)
   - [5.6 Leakage-Free Machine Learning, Purged CV & Econometrics](#56-leakage-free-machine-learning-purged-cv--econometrics)
   - [5.7 Risk Covariance Shrinkage, RMT Denoising & Causal Turbulence](#57-risk-covariance-shrinkage-rmt-denoising--causal-turbulence)
   - [5.8 Portfolio Construction, Sorts, FMP & Optimization Suite](#58-portfolio-construction-sorts-fmp--optimization-suite)
   - [5.9 Transaction Cost & Financing Models](#59-transaction-cost--financing-models)
   - [5.10 Strategy Specification, Causal Rebalancer & BacktestEngine](#510-strategy-specification-causal-rebalancer--backtestengine)
   - [5.11 Institutional Performance Analytics, Euler Attribution & Fama-MacBeth](#511-institutional-performance-analytics-euler-attribution--fama-macbeth)
   - [5.12 Publication-Quality Visualization](#512-publication-quality-visualization)
   - [5.13 Free Equity Data Layer & Survivorship-Bias Controls](#513-free-equity-data-layer--survivorship-bias-controls)
   - [5.14 Signal Monitor & Daily Report](#514-signal-monitor--daily-report)
   - [5.15 Equity Factor Library, Factor Zoo Test & Combinations](#515-equity-factor-library-factor-zoo-test--combinations)
   - [5.16 Sharpe Inference, Selection Controls, Adaptive Covariance & Portfolio Shrinkage](#516-sharpe-inference-selection-controls-adaptive-covariance--portfolio-shrinkage)
   - [5.17 Forecasts Outside the Risk Model, Portfolios with Few Names & Constraint Attribution](#517-forecasts-outside-the-risk-model-portfolios-with-few-names--constraint-attribution)
   - [5.18 Hedged Labels & Hedged Portfolios for Machine Learning](#518-hedged-labels--hedged-portfolios-for-machine-learning)
   - [5.19 Short Lists of Stocks to Buy](#519-short-lists-of-stocks-to-buy)
   - [5.20 A Short List of Top Picks: When to Replace a Pick, How Many, and the Odds](#520-a-short-list-of-top-picks-when-to-replace-a-pick-how-many-and-the-odds)
   - [5.21 The Winner of Many Trials, Rebalance Timing Luck & Whole Shares](#521-the-winner-of-many-trials-rebalance-timing-luck--whole-shares)
   - [5.22 Forecast Standard Errors, What a Complex Model Learned & the Promotion Ledger](#522-forecast-standard-errors-what-a-complex-model-learned--the-promotion-ledger)
6. [Quickstart Walkthroughs](#6-quickstart-walkthroughs)
7. [Comprehensive End-to-End Showcases (`examples/`)](#7-comprehensive-end-to-end-showcases-examples)
8. [Repository Structure & Test Suite](#8-repository-structure--test-suite)
9. [Academic References](#9-academic-references)
10. [License](#10-license)

---

## 1. Design Philosophy & Causal Guarantees

Quantitative backtests most commonly fail in production due to subtle look-ahead leaks, overlapping-horizon $t$-statistic inflation, ill-conditioned sample covariance matrices, and unrealistic friction modeling. FactorLab addresses each of these at the architectural level:

- **Strict `BaseTransform` (`fit` / `transform`) Contract:** Every feature, normalizer, orthogonalizer, signal generator, PCA estimator, and portfolio optimizer inherits from `factorlab.core.BaseTransform`. Calling `transform()` before `fit()` raises a `RuntimeError`.
- **Stateful Train $\to$ Out-of-Sample Continuation:** `RollingTransform` and `ExpandingTransform` retain trailing in-sample history buffers during `fit()` so subsequent out-of-sample `transform(X_oos)` calls produce bit-identical values to a full-sample causal rolling pass (`0.0` boundary discontinuity), while `R2PCA` enforces deterministic sign-anchored eigenvector alignment across rolling windows.
- **Cross-Sectional (`axis="cs"`) vs. Time-Series (`axis="ts"`) Panel Safety:** Operations automatically group by timestamp (`level=0`) for cross-sectional ranking/normalization/orthogonalization or by asset (`level=1`) for rolling/expanding time-series windows without cross-asset contamination.
- **Overlapping-Horizon & Multiple-Testing Rigor:** Multi-day forward return IC summaries use **Newey-West Bartlett HAC** standard errors; stateful pipelines and wrappers automatically purge unrealized $h$-step forward labels; ML cross-validation uses **Purged K-Fold** and **Combinatorial Purged Cross-Validation (CPCV)** with explicit label-horizon purging and embargoing; strategy selection reports **Probabilistic Sharpe Ratio (PSR)**, **Deflated Sharpe Ratio (DSR)**, **Minimum Track Record Length (MinTRL)**, **CSCV Probability of Backtest Overfitting (PBO)**, and **Romano & Wolf (2005, 2016) Stationary Block-Bootstrap Stepdown FWER** + **Harvey-Liu-Zhu (2016) BHY FDR** $q$-values.
- **Realistic Market Microstructure & Portfolio Accounting:** `BacktestEngine` separates pre-trade execution costs (commissions + dynamic **Ardia et al. 2024 `EDGE`** half-spreads + **Almgren-Chriss** square-root market impact) from per-bar cash holding/financing costs (equity `short_borrow` or perpetual futures `perp_funding`), freezes positions on halted/missing-price bars, and prevents post-wipeout leverage sign flips.

---

## 2. End-to-End Architecture

```mermaid
flowchart LR
    A["Raw Market & Fundamental Data<br/>(OHLCV, Dividends, SEC PIT, ETFs, Rates)"] --> B["Universe & Feature Pipeline<br/>(LiquidityFilter, Pipeline, Rolling R2PCA)"]
    B --> C["Alpha Factor Library<br/>(9 Families + Symmetric Lowdin Orthogonalize)"]
    C --> D["Targets & Factor Tear-Sheets<br/>(Forward/Excess/Residual, Triple-Barrier, HAC IC)"]
    D --> E["Signals & Asset-Pricing ML<br/>(IC Combiner, DualSignal, IPCA, RFF Ridge, SPCA)"]
    E --> F["Risk, Tail & Jump Regimes<br/>(QIS/LIS/GIS, Gerber GS2, Tail Dep, Turbulence, SJM)"]
    F --> G["Portfolio Construction & 16 Optimizers<br/>(Sorts, FMP, MinVol, ERC, HRP, HERC, NCO, CVaR, CDaR, BL, MVO, ConicMVO, GP)"]
    G --> H["Composite Cost & Financing Models<br/>(Commission, EDGE Spread, Sqrt Impact, Short Borrow)"]
    H --> I["Causal Event-Driven BacktestEngine<br/>(Horizon Purging, Holiday Rebalancer, Drift Accounting)"]
    I --> J["Institutional Analytics & Charts<br/>(PSR/DSR/MinTRL/PBO, Romano-Wolf FWER, Euler, Fama-MacBeth)"]
```

---

## 3. Installation

### Standard Installation

```bash
git clone https://github.com/ricnov/factorlab.git
cd factorlab
pip install -e .
pip install -e ".[openap]"   # optional: adds pyarrow, needed only to read the Open Source Asset Pricing files
```

### Development & Testing Environment (with `uv` or `pip`)

```bash
# Using uv (recommended)
uv pip install --system -e ".[openap]" pytest

# Or using standard pip
pip install -e ".[openap]" pytest jupyter
```

### Core Dependencies (`pyproject.toml`)

- **Numerical & Econometrics:** `numpy >= 1.23.3`, `pandas >= 2.2.1`, `scipy >= 1.9.1`, `statsmodels >= 0.13.2`
- **Convex & Conic Optimization:** `cvxpy >= 1.4.3`, `clarabel >= 0.9.0`, `cvxopt >= 1.3.2`
- **Machine Learning:** `scikit-learn >= 1.4.1`, `xgboost == 2.0.3`, `joblib >= 1.2.0`
- **Live Market Data & Visualization:** `yfinance >= 0.2.40`, `matplotlib >= 3.6.0`, `seaborn >= 0.12.1`, `plotly >= 5.11.0`, `pillow >= 9.0.0`
- **Optional:** `lxml` (only to read the Wikipedia S&P 500 tables in `fetch_sp500_universe`); `pyarrow >= 14` (extra `openap`, only to read the Parquet files of `OpenAssetPricingClient`)

---

## 4. Data Model & Panel Conventions

FactorLab operates natively on standard `pandas.DataFrame` structures:

1. **Multi-Asset Panel (`MultiIndex`):**
   - Index levels: `["date", "ticker"]` where level `0` is a sorted `pd.DatetimeIndex` and level `1` is the asset identifier (`str`).
   - Standard market columns: `open`, `high`, `low`, `close`, `volume` (plus optional `mkt_cap`, point-in-time fundamentals, `rf_daily`, `funding_rate`, or `short_borrow_rate`).
   - `factorlab.data.sources.load_us_equity_panel` builds this panel from free sources and adds `in_universe`, `sic`, `industry`, `mkt_cap` and filing-dated fundamentals (section 5.13).
2. **Single-Asset or Wide Return Matrix (`DatetimeIndex`):**
   - Index: sorted `pd.DatetimeIndex`.
   - Wide return matrices (`dates x tickers`) are consumed directly by `RiskMetrics`, `PortfolioOptimizer`, `FMP`, `Metrics`, `Performance`, `romano_wolf_stepdown`, and `probability_of_backtest_overfitting`.
3. **Annualization Conventions (`ann_factor`):**
   - US/Global Equities & ETFs: `ann_factor = 252` (daily), `52` (weekly), `12` (monthly).
   - 24/7 Digital Assets: `ann_factor = 365` (daily). When omitted, FactorLab infers `ann_factor` automatically from index frequency and weekend bar presence.

---

## 5. Module-by-Module Reference

### 5.1 Core Pipeline, Stateful Wrappers & Universe Filtering

| Component | Import Path | Description |
| :--- | :--- | :--- |
| `BaseTransform` | `factorlab.core` | Abstract base class enforcing `inputs` validation and stateful `fit()` $\to$ `transform()` execution. |
| `Pipeline` | `factorlab.core` | Sequential single-pass `fit_transform()` and OOS `transform()` compositor for arbitrary `BaseTransform` steps. |
| `R2PCA` | `factorlab.core.estimators` | Sign-anchored Rust-inspired Rolling/Regularized PCA estimator with deterministic eigenvector orientation. |
| `RollingTransform` | `factorlab.core.time_series` | Wraps any `BaseTransform` over sliding windows of length `window_size`, preserving trailing state across OOS splits and automatically purging unrealized $h$-period forward target rows during `fit()`. |
| `ExpandingTransform` | `factorlab.core.time_series` | Wraps any `BaseTransform` over causal expanding windows (`min_obs`), supporting seamless OOS continuation and forward-target horizon purging. |
| `LiquidityFilter` | `factorlab.data.universe` | Screens panel assets by rolling/smoothed dollar `NotionalValue` threshold (`thresh`) or top-$N$ cross-sectional liquidity rank (`rank=True, n_assets=N, lags=1`), excluding halted/zero-volume bars prior to ranking. |

---

### 5.2 Feature Engineering & Mathematical Transforms

All transforms live in `factorlab.features` and `factorlab.features.transforms` and compose cleanly inside `Pipeline`:

| Category | Classes | Key Capabilities |
| :--- | :--- | :--- |
| **Returns** | `PctChange`, `LogReturn`, `Difference`, `CumulativeReturn`, `TotalReturn`, `Returns` | Simple/log multi-lag returns, base-indexed cumulative wealth, and total return accounting for financing (`financing_col`) and cash dividends (`dividend_col`). |
| **Price & Volume** | `VWAP`, `NotionalValue` | Rolling volume-weighted average price and dollar turnover / average daily volume (ADV). |
| **Normalization** | `ZScore`, `RobustZScore`, `ModZScore`, `MinMaxScaler`, `Percentile`, `ATRScaler`, `PowerTransform`, `Center`, `Normalization` | Cross-sectional (`axis="cs"`) or rolling/expanding/fixed time-series (`axis="ts"`) scaling with optional winsorization. |
| **Orthogonalization** | `Orthogonalize` | Scale-invariant correlation-based symmetric **Löwdin (1970) / Klein & Chow (2013)** orthogonalization ($\mathbf{Z}_{\perp} = \mathbf{Z} \mathbf{C}^{-1/2}$) preserving each factor's original mean, scale, and identity while removing cross-factor collinearity across `axis="cs"` or `axis="ts"`. |
| **Ranking & Bins** | `Rank`, `Quantize`, `Discretize` | Cross-sectional or rolling time-series percentile ranking and $Q$-quantile bucket assignment. |
| **Dispersion & Moments** | `Dispersion`, `StandardDeviation`, `Variance`, `InterquartileRange`, `MedianAbsoluteDeviation`, `AverageTrueRange`, `MinMax`, `Quantile`, `Skewness`, `Kurtosis` | Parametric and robust higher-moment / dispersion estimators across panel or time-series axes. |
| **Smoothing & Aggregation** | `WindowSmoother`, `WeightedSum` | Panel-safe rolling kernel smoothers (`gaussian`, `hamming`, `hann`, `bartlett`, `blackman`, `kaiser`, `triang`) and weighted linear combinations. |
| **Cross-Asset Regression** | `Betas`, `Residuals`, `IdiosyncraticReturns`, `Ratios` | Rolling/expanding univariate & multivariate factor betas, regression residuals, idiosyncratic return extraction, and fundamental ratios. |

---

### 5.3 Alpha Factor Library & Tear-Sheet Analytics

FactorLab ships **9 factor families** under `factorlab.factors.library` (plus `CryptoC4FactorSuite` in `factorlab.research.sota`), accessible either via individual factor classes or unified family facades (`Trend`, `Reversal`, `Value`, `Carry`, `Vol`, `LowRisk`, `Liquidity`, `Skew`, `Size`):

| Family | Facade & Estimators | Methodology Highlights |
| :--- | :--- | :--- |
| **Trend & Momentum** | `Trend`, `PriceMomentum`, `OvernightMomentum`, `InformationDiscreteness`, `High52Week`, `EWMA`, `IdiosyncraticEWMA`, `TripleEWMADifference`, `MWDifference`, `Breakout`, `TimeTrend`, `PriceAcceleration`, `AlphaMomentum`, `Intensity`, `ADX`, `RSI`, `Stochastic`, `SNR`, `Energy`, `Divergence` | Classical $12\text{M}-1\text{M}$ / $6\text{M}-1\text{M}$ `PriceMomentum`, **Lou, Polk & Skouras (2019)** overnight vs. intraday clientele `OvernightMomentum` (`overnight`, `intraday`, `tug_of_war`), **Da, Gurun & Warachka (2014)** Frog-in-the-Pan continuous-information `InformationDiscreteness`, **George & Hwang (2004)** 52-week high proximity anchoring (`High52Week`), `AlphaMomentum`, `Intensity`, `SNR`, and `TimeTrend`. |
| **Reversal** | `Reversal`, `LinearDeviation`, `MWDeviation`, `IdiosyncraticDeviation`, `RSIDetrended` | Short-horizon mean-reversion from rolling linear trendlines, moving-window averages, factor-neutralized idiosyncratic deviations, and detrended RSI oscillators. |
| **Value** | `Value`, `ValueRatio`, `ValueResidual` | Point-in-time fundamental-to-market ratios ($B/M$, $E/P$, $S/P$) and log-linear cross-sectional/time-series fair-value regression residuals (`ValueResidual`). |
| **Carry** | `Carry`, `Yield`, `CarryVol` | Realized equity dividend carry, FX/rates yield spreads, perpetual funding rate carry, and volatility-adjusted carry ratios. |
| **Volatility** | `Vol`, `YangZhang`, `GarmanKlass`, `Parkinson`, `RogersSatchell`, `ATR`, `IVol`, `STD`, `IQR`, `MAD` | **Yang & Zhang (2000)** minimum-variance drift- and opening-jump-independent OHLC volatility, **Garman-Klass**, **Parkinson**, **Rogers-Satchell**, and multi-factor OLS idiosyncratic volatility (`IVol`). |
| **Low-Risk** | `LowRisk`, `Beta`, `DownsideBeta`, `MaxDD` | **Frazzini & Pedersen (2014)** Betting-Against-Beta (`Beta`), **Ang, Chen & Xing (2006)** conditional market-crash `DownsideBeta`, and vectorized window-local rolling maximum drawdown (`MaxDD`). |
| **Liquidity & Microstructure** | `Liquidity`, `EDGE`, `HighLowSpreadEstimator`, `Amihud`, `PastorStambaughLiquidity`, `RollSpread`, `NotionalValue` | Vectorized $O(T)$ **Ardia, Guidotti & Kroencke (2024)** `EDGE` OHLC spread, **Pástor & Stambaugh (2003)** signed-dollar-volume return-reversal liquidity ($\gamma_{i,t}$), **Roll (1984)** serial-covariance effective spread, **Corwin & Schultz (2012)** high-low spread, and **Amihud (2002)** illiquidity. |
| **Skewness, Salience & Lottery** | `Skew`, `SkewnessFactor`, `ISkew`, `Salience`, `Coskewness`, `MaxMin`, `Max`, `Min` | **Cosemans & Frehen (2021)** Bordalo-Gennaioli-Shleifer Salience Theory value (`Salience`), **Harvey & Siddique (2000)** standardized systematic `Coskewness`, idiosyncratic skewness (`ISkew`), and **Bali, Cakici & Whitelaw (2011)** `MaxMin`. |
| **Size** | `Size` | Log market capitalization (`log=True, sign_flip=True` for Small-Minus-Big $-\ln(\text{MktCap})$ scoring). |
| **Digital Assets (C-4)** | `CryptoC4FactorSuite` (`factorlab.research.sota`) | Academic 4-factor crypto suite (`cmom_14`, `csize`, on-chain `cvalue`, and market-dispersion regime-scaled `ccarry_adaptive`). |

#### Factor Evaluation & Tear-Sheets (`factorlab.factors.analysis`)

- `compute_ic(factor, forward_returns, method="spearman" | "pearson")`: Per-date cross-sectional Information Coefficient series.
- `ic_summary(ic_series, ann_factor=252, horizon=21)`: Mean IC, IC volatility, annualized ICIR, hit rate, and **Newey-West Bartlett HAC $t$-statistics** accounting for $(h - 1)$-lag serial correlation in overlapping forward returns.
- `compute_quantile_returns`, `quantile_spread`, `quantile_turnover`, `factor_autocorrelation`, and one-call `create_factor_tear_sheet(...)`.
- `ic_decay(factor, returns, horizons=(1, 5, 10, 21, 63))`: IC by forecast horizon, both against cumulative $h$-bar returns (HAC $t$-statistics) and against the single bar $t+h$ (`marginal_ic`, the decay profile of the signal).
- `net_factor_returns(factor, returns, cost_bps=10, holding_period=1, lag=0, long_only=False)`: Simulates the top-minus-bottom (or long-only, or rank-weighted) factor portfolio bar by bar, measures turnover against drifted weights exactly as `BacktestEngine` does, and reports gross and net returns, Sharpe ratios, HAC $t$-statistics, annual turnover and the **breakeven one-way cost** in basis points. `holding_period=h` uses **Jegadeesh & Titman (1993)** overlapping cohorts; `cost_bps` may be a per-asset panel (for example an `EDGE` half-spread).
- `cost_sensitivity(factor, returns, cost_grid_bps=(0, 5, 10, 20, 50), holding_periods=(1, 5, 21))`: Net annualized return and Sharpe across trading costs and holding periods (**Novy-Marx & Velikov 2016**), showing which rebalancing speed survives the costs you pay.

```python
from factorlab.factors.analysis import cost_sensitivity, ic_decay, net_factor_returns

# `factor` and `ret` are (date, ticker) Series; ret at date t is the return earned over (t-1, t]
print(ic_decay(factor, ret, horizons=(1, 5, 21)))
stats = net_factor_returns(factor, ret, cost_bps=15, holding_period=5, lag=1)
print(stats["ann_gross"], stats["ann_net"], stats["ann_turnover"], stats["breakeven_cost_bps"])
print(cost_sensitivity(factor, ret)["ann_net_return"])   # rows: holding period, columns: cost in bps
```

---

### 5.4 Targets, Triple-Barrier Labels & Return Estimators

Located in `factorlab.targets`:

- `ForwardReturns(input_col="close", horizon=h, ret_type="simple" | "log")`: Multi-horizon forward return targets aligned at decision date $t$.
- `ExcessReturns(return_col=..., benchmark="cs_mean" | "cs_median" | col_name)`: Cross-sectionally demeaned or benchmark-excess target returns.
- `ResidualReturns(return_col=..., factor_cols=[...], axis="cs" | "ts")`: Factor-neutralized forward alpha targets (e.g., beta- and size-neutralized forward returns).
- `TripleBarrierLabels(price_col="close", vol_col="yz_vol_21", pt_mult=2.0, sl_mult=2.0, max_holding=10)`: **López de Prado (2018)** dynamic volatility-scaled profit-taking, stop-loss, and vertical time-expiration labels (`{-1, 0, +1}`), barrier touch returns, and holding durations. *(Pass unannualized bar volatility matching the bar horizon.)*
- `ReturnEstimators(returns, method="ewma" | "historical_mean" | "median" | "rolling_mean" | "rolling_median" | "rolling_sharpe")`: Causal expected return vectors for portfolio optimization.

---

### 5.5 Signal Construction & Antonacci Dual Momentum

Located in `factorlab.signals`:

- `OptimalICFactorCombiner(factor_cols=[...], target_col="fwd_ret_21", horizon=21, window_type="rolling" | "expanding" | "fixed", shrinkage=0.35, long_only_factors=False)`: **Qian, Hua & Sorensen (2007)** shrunk IC-covariance optimal alpha combiner ($\mathbf{w}_t^* \propto \tilde{\boldsymbol{\Sigma}}_{\text{IC}}^{-1}\boldsymbol{\mu}_{\text{IC}}$ with exact KKT non-negative QP solver when `long_only_factors=True`), strictly purging the trailing $h$ unrealized dates before estimating $(\boldsymbol{\mu}_{\text{IC}}, \boldsymbol{\Sigma}_{\text{IC}})$.
- `ScoreSignal(input_col=..., axis="cs" | "ts", mapping="tanh" | "norm" | "logistic" | "adj_norm")`: Smoothly maps unbounded z-scores into bounded $[-1, +1]$ (long-short) or $[0, 1]$ (long-only) conviction weights.
- `RankSignal` & `QuantileSignal`: Continuous cross-sectional or rolling time-series rank and quantile signals.
- `DiscreteQuantileSignal`: Long top-quantile / short bottom-quantile discrete portfolio indicators (`{-1, 0, +1}`).
- `SignalGenerator`: Unified factory for time-series and cross-sectional signal pipelines.
- `DualSignal(ts_col=..., cs_col=..., mode="blend" | "gate" | "filter" | "multiply", weight_ts=0.25)`: **Antonacci (2014)** Dual Momentum combining absolute time-series trend regime signals with relative cross-sectional alpha rankings.
- `Signal`: Multi-factor research engine providing cross-sleeve `signal_dispersion()`, Spearman/Pearson `signal_correlation()`, and turnover-adjusted `compute_signal_returns(lags=1, t_cost=...)`.

---

### 5.6 Leakage-Free Machine Learning, Purged CV & Econometrics

Located in `factorlab.learning` and `factorlab.learning.param_grid_search`:

- **Panel Asset-Pricing & High-Complexity ML:**
  - `IPCA`: **Kelly, Pruitt & Su (2019, *JFE*)** Instrumented Principal Component Analysis (\(r_{i,t \to t+h} = \mathbf{z}_{i,t}^{\top}\boldsymbol{\Gamma}_{\alpha} + \mathbf{z}_{i,t}^{\top}\boldsymbol{\Gamma}_{\beta}\mathbf{f}_{t \to t+h} + \varepsilon_{i,t \to t+h}\)) via Alternating Least Squares in managed-portfolio space with orthonormal constraints \(\boldsymbol{\Gamma}_{\beta}^{\top}\boldsymbol{\Gamma}_{\beta} = \mathbf{I}_{K}\) and \(\boldsymbol{\Gamma}_{\beta}^{\top}\boldsymbol{\Gamma}_{\alpha} = \mathbf{0}\), dimensionless trace-scaled regularization, `total_r2()`, `predictive_r2()`, and `horizon`-purged walk-forward `rolling_predict()`.
  - `RandomFourierFeaturesRidge`: **Kelly, Malamud & Zhou (2024, *JF*)** multi-bandwidth trigonometric Random Fourier Features Ridge predictor ($\boldsymbol{\Phi}(\mathbf{x}) = M^{-1/2}[\cos(\mathbf{W}\mathbf{x}), \sin(\mathbf{W}\mathbf{x})]$) with exact primal ($P \le N$) and Woodbury dual ($P > N$) linear algebra for deep overparameterized $P / T \gg 1$ ("virtue of complexity") regimes and `horizon`-purged `rolling_predict()`.
- **Leakage-Free Cross-Validation:**
  - `PurgedKFold(n_splits=5, embargo_pct=0.02, horizon=21)`: Purges training observations whose $h$-bar forward label intervals overlap test fold timestamps and applies a post-test embargo buffer.
  - `CombinatorialPurgedCV(n_splits=6, n_test_splits=2, embargo_pct=0.02, horizon=21)`: Generates all $\binom{N}{k}$ purged train/test combinations and reconstructs $\varphi = \frac{k}{N}\binom{N}{k}$ complete leak-free out-of-sample backtest paths (`get_path_assignments()`).
- **Walk-Forward Supervised Learning:**
  - `Regression`: Unified walk-forward panel/time-series regressor (`ols`, `ridge`, `lasso`, `elastic_net`, `huber`, `quantile`, `rf`, `extra_trees`, `gbr`, `xgboost`, `mlp`) with explicit `target_lookahead`, `target_horizon` purging under `oos=True`, `expanding_predict()`, and `rolling_predict()`.
  - `SPCA`: **Huang, Jiang, Tong, Tu & Zhou (2022)** Supervised Principal Component Analysis screening features by univariate target correlation before extracting latent factors—retaining live out-of-sample forecasts on the unlabeled tail timestamp.
  - `Forecast` & `Classification`: Expanding/rolling multi-lag forecasting (`rmse`, `mae`, `r2`) and probabilistic regime/triple-barrier classification (`predict_proba()`, `roc_auc`, `log_loss`, `f1`, `accuracy`).
  - `SKLearnWrapper` & `strategy_param_grid_search`: Embeds any scikit-learn estimator inside a FactorLab `Pipeline` (with `horizon`-aware warmup purging) and evaluates multi-parameter signal/cost grids.
- **Unsupervised Learning, Feature Selection & Time-Series Econometrics:**
  - `PCAWrapper`, **Tipping & Bishop (1999)** EM/SVD missing-data Probabilistic PCA (`PPCA`), and `R2PCA`.
  - `FeatureSelection`: LARS (`lars()`), Lasso path, Mutual Information, and Random Forest feature ranking.
  - `TimeSeriesAnalysis`: Stationarity (ADF, KPSS), serial correlation (Ljung-Box, ACF/PACF), Engle-Granger cointegration, and multivariate `granger_causality()`.

---

### 5.7 Risk Covariance Shrinkage, RMT Denoising & Causal Turbulence

Located in `factorlab.risk.RiskMetrics` and `factorlab.research`:

| Estimator | Call Signature | Methodology |
| :--- | :--- | :--- |
| **Sample & EWMA** | `RiskMetrics.covariance(R)`, `RiskMetrics.exponential_covariance(R, span=63)` | Classical sample covariance and exponentially weighted moving covariance. |
| **Downside Semi-Covariance** | `RiskMetrics.semi_covariance(R, return_thresh=0.0, ddof=0)` | Lower-partial-moment downside co-movement matrix $\frac{1}{T-\text{ddof}}\mathbf{R}_{-}^{\top}\mathbf{R}_{-}$. |
| **Linear Shrinkage** | `RiskMetrics.ledoit_wolf(R)`, `RiskMetrics.oas(R)` | **Ledoit & Wolf (2004)** and **Chen et al. (2010)** Oracle Approximating Shrinkage. |
| **Analytical Nonlinear Shrinkage** | `RiskMetrics.nonlinear_shrinkage(R)` | **Ledoit & Wolf (2020)** Hilbert-transform analytical nonlinear eigenvalue shrinkage. |
| **QIS / LIS / GIS (2022)** | `qis_covariance(R)`, `lis_covariance(R)`, `gis_covariance(R)` | **Ledoit & Wolf (2022, *Bernoulli*)** Quadratic-, Linear-, and Geometric-Inverse Shrinkage with Pool-Adjacent-Violators (PAVA) isotonic smoothing and exact scale equivariance (`risk_estimator="qis_covariance"`). |
| **PSD Gerber Co-Movement (2022)** | `gerber_statistic(R, threshold=0.5, variant="gs2")`, `gerber_covariance(R)` | **Gerber, Markowitz, Ernst et al. (2022 *JPM* & 2023)** thresholded concordance/discordance co-movement (`gs2`, `gs1`, `gs0`) filtering small return noise while preserving provable positive semi-definiteness and machine-precision scale equivariance (`risk_estimator="gerber_covariance"`). |
| **Tail Co-Exceedance Contagion** | `tail_dependence_matrix(R, quantile=0.10, tail="lower")` | **Sibuya (1960) / Schmidt & Stadtmüller (2006)** PSD Gram-normalized pairwise crash (`lower`) and boom (`upper`) tail co-exceedance probabilities (`RiskMetrics.tail_dependence`). |
| **Marchenko-Pastur RMT Denoising** | `RiskMetrics.denoised_covariance(R, detone=False)` | **López de Prado (2020)** Random Matrix Theory Marchenko-Pastur noise-bulk eigenvalue clipping with trace preservation and optional market-eigenmode detoning (`detone=True`). |
| **Causal Turbulence Decomposition** | `RiskMetrics.turbulence_index(R, component=..., window_type="rolling", window_size=126)` | **Kritzman & Li (2010)** & **Kinlaw & Turkington (2013)** Mahalanobis `turbulence`, `correlation_surprise`, and `magnitude_surprise` ($\text{Turbulence}_t = \text{CorrSurprise}_t \times \text{MagSurprise}_t$) free of future delisting lookahead. |
| **Statistical Jump Model Regimes** | `StatisticalJumpModel(n_states=2, jump_penalty=25.0)` | **Bemporad et al. (2018)**, **Nystrup et al. (2020)** & **Shu, Yu & Mulvey (2024)** $O(TK)$ Viterbi jump-penalized temporal clustering with deterministic Bull (`0`) $\to$ Bear (`K-1`) ordering, causal forward-filtered `transform()` / `predict_online()`, and `MultiIndex` `Pipeline` compatibility. |

#### Fundamental Factor Risk Model (`factorlab.risk.FactorRiskModel`)

A characteristic-based cross-sectional risk model written inside FactorLab, with no extra dependency: $\mathbf{r}_t = \mathbf{B}_{t-1}\mathbf{f}_t + \boldsymbol{\varepsilon}_t$ and $\boldsymbol{\Sigma}_t = \mathbf{B}_t\mathbf{F}_t\mathbf{B}_t^{\top} + \mathbf{D}_t$, with a market factor, industry factors, optional country factors and standardized style factors.

| Step | Method |
| :--- | :--- |
| **Exposures** | Winsorized and standardized in each cross-section (capitalization-weighted mean, equal-weighted standard deviation). A missing characteristic gets the neutral exposure 0 or, with `missing_exposures="fit"`, the value fitted from the stock's industry and size (USE4 notes, section 2.2). |
| **Factor returns** | One weighted least-squares regression per date on exposures lagged by `exposure_lag` bars, with `regression_weights="sqrt_cap"`, `"equal"` or `"inv_specific_var"` (two stages). The capitalization-weighted industry factor returns are constrained to sum to zero, so the market factor is the return of the cap-weighted estimation universe (**Menchero, Orr & Wang 2011**, USE4). With `country_col` the countries are a second group of 0/1 factors with the same constraint of their own, as in the Barra global models: a stock loads on the market, on its industry and on its country. |
| **Factor covariance** | Exponentially weighted with separate half-lives for volatilities and correlations (`vol_half_life`, `corr_half_life`), optional Newey-West lags of their own (`nw_lags`, `corr_nw_lags`) and correlation shrinkage (`shrinkage`), corrected for the sampling error of the estimated factor returns, $\operatorname{Var}(\hat{\mathbf{f}}) = \mathbf{F} + \mathbb{E}[\mathbf{P}\mathbf{D}\mathbf{P}^{\top}]$ (**Paleologo 2025**). The correction is bounded in every direction: no factor and no combination of factors keeps less than 10% of the variance of its estimated returns. |
| **Eigenfactor adjustment** | Sampling error spreads the eigenvalues of estimated correlations, so the combinations of factors that look safest are riskier than predicted, and an optimizer loads on those. The bias of each eigenvalue is measured by simulating the model's own estimator (**Menchero, Wang & Orr 2012**, USE4), the eigenvalues are rescaled and the eigenvectors kept. It acts on the correlations only, so the volatility forecast of every single factor is unchanged (`eigen_adjust`, on by default; `eigen_scale`, `eigen_simulations`, `eigen_refresh`, `random_state`). |
| **Specific risk** | Exponentially weighted, corrected for the degrees of freedom the regression uses and shrunk towards the mean of the size decile. A short history is blended with the structural variance of the USE4 notes (`specific_structural`, on by default): what a regression of specific volatility on exposures and size says of stocks like it, plus the risk of the factors it has no exposure to yet. Measured in the subsection on short histories below. Optional Newey-West lags (`specific_nw_lags`) enter as a multiple of the variance of one bar, measured over a half-life of its own (`specific_nw_half_life`). |
| **Regime adjustment** | Both parts are rescaled by the recent ratio of realised to predicted cross-sectional variance, the volatility regime adjustment of USE4 (`regime_half_life`, 21 bars by default; a shorter value reacts faster to a volatility shock and is noisier in calm markets). It compares the returns of one bar with the variances predicted for one bar, so Newey-West lags pass through it. For specific risk it is the capitalization-weighted mean of the squared standardized specific returns, read from the stocks whose forecast is all their own history when there are at least 30 of them (subsection on short histories below). `regime_persistence` (off by default) lets the multiplier return to normal over the `horizon` instead of staying at the level of today (`docs/linked_and_residual_risk.md`). |
| **Market factor volatility** | The market factor has a GARCH(1,1) forecast of its own, and the factor covariance is scaled to it as in the **Barra Risk Model Handbook** (`market_vol="garch"`, the default for a model with a market factor since December 2026); `horizon` makes that forecast for several bars. `market_vol=None` leaves the market factor with the exponentially weighted variance of every other factor. Measured in the subsection on the market factor below. |
| **Factors that start late** | A new industry label, or a style that needs a year of prices, has no history when it appears. From the day assets load on it, the factor has the median variance of the established factors of its group and no correlation with the others; its own estimates take over linearly over its first `min_history` returns (60 by default). Until then it stays out of the regime adjustment and of the eigenfactor adjustment. A factor that has had no return for more than `min_history` regressions (a label that was folded away, an industry that lost its stocks) is forgotten, and phased in again if it comes back. |
| **Universe** | `universe_col` (for example the `in_universe` flag of the free data layer) restricts the regressions. Assets outside it still get exposures and forecasts; names that left the panel get none. |
| **Extensions** | `link_factor_covariances` joins the models of several markets and leaves each as it is; `ResidualFactorOverlay` adds the principal components of the specific returns, for lists from one narrow industry; `StatisticalRiskModel` is a second model from returns alone and `AveragedRiskModel` the mean of several, for optimizers that look for low risk; `AlphaAlignedRiskModel` charges the part of a forecast the factors do not explain (section 5.17). Evidence and limits: `docs/linked_and_residual_risk.md`. |

```python
from factorlab.risk import FactorRiskModel

# panel: (date, ticker) MultiIndex with `ret`, `mkt_cap`, an `industry` label and raw style characteristics
model = FactorRiskModel(
    style_factors=["momentum", "value", "size", "volatility"],
    industry_col="industry",
    weight_col="mkt_cap",
    universe_col="in_universe",                       # optional: point-in-time index membership
).fit(panel)

date = model.dates_[-1]
B, F, D = model.factor_structure(date)                # exposures, factor covariance, specific variances (per bar)
cov = model.covariance(date)                          # B F B' + diag(D) for the assets with a forecast
risk = model.decompose(weights, date, benchmark)      # tracking error split into market, industry, country, style, specific
betas = model.predicted_beta(date, benchmark)
model.summary()                                       # per factor: annualized return and volatility, mean |t|
```

Every forecast as of a date uses data up to that date only, and fitting on a longer panel does not change an earlier forecast. Also available: `factor_returns_`, `specific_returns_`, `t_stats_`, `eigen_bias_`, `pure_factor_portfolios(date)` and `precision(date)` (Woodbury inverse). The model was calibrated on simulated markets with a known covariance (section 7.4); run the scorecard below on your own panel before relying on the defaults.

**Figures measured before 18 December 2026.** The comparisons of this subsection, and those of the subsections on finer industries, countries and styles, were run on the model as it was then: the market factor with its own exponentially weighted variance (`market_vol=None`). They set variants of the model side by side that share the market factor, mostly on portfolios in which the market cancels, and those the market factor's forecast does not move (section 7.5). For the minimum-variance portfolio of the S&P 500 panel the levels with the forecast are a bias statistic of 1.01 instead of 0.97 and a realised volatility of 12.0% instead of 12.2% with 12 sectors and eight styles, and of 11.6% instead of 11.8% with the 49 industries folded at 10 and fifteen styles.

What the eigenfactor adjustment and the bound change, measured on simulated markets (`simulate_factor_panel`, 1,300 days, bias statistics averaged over 3 to 4 seeds; 1.00 is calibrated, above 1 the risk was under-predicted):

| Simulated market | Period | Min-variance bias, before | after | Least risky eigenfactors, before | after | Equal-weighted portfolio, before | after |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 300 stocks, 20 factors | first year of forecasts | 1.18 | 0.99 | above 100 | 1.07 | 1.00 | 1.00 |
| | later | 1.04 | 0.99 | 1.15 | 1.03 | 1.00 | 1.00 |
| 500 stocks, 51 factors (12 stocks per industry) | first year of forecasts | 1.19 | 0.95 | above 1,000 | 1.31 | 0.94 | 0.93 |
| | later | 1.07 | 0.98 | above 1,000 | 1.08 | 0.98 | 0.97 |

"Least risky eigenfactors" are the five eigenvectors of the factor covariance with the lowest predicted variance after the redundant one, scored against the true factor returns of the simulation. "Above 100" is not a typing error: before the bound, the noise correction left combinations of factors with a predicted variance of zero, 17 of them at the first forecast date of the 51-factor market. With 13 factors and two years of history the adjustment changes little (minimum-variance bias 1.01 before, 0.98 after, 8 seeds).

The same comparison on real prices, the S&P 500 panel of section 7.5 (about 490 stocks, 12 industries and 8 styles, one-day forecasts):

| Real S&P 500 prices | Forecast days | Min-variance bias, before | after | Min-variance QLIKE, before | after | Least risky eigenfactor portfolios, bias before | after |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First year of a model (panels starting at 8 dates from 2014 to 2025) | 8 x 254 | 1.23 | 0.99 | 1.60 | 1.48 | 1.28 | 1.11 |
| Model with 3 to 14 years of history (2016 to December 2026) | 2,752 | 1.01 | 0.97 | 1.52 | 1.54 | 1.12 | 1.09 |

A young model under-predicts the risk of the portfolio optimized on it by about a fifth, and the adjustment removes that. With a long history there is little left to remove: the minimum-variance figure moves from 1% under to 3% over, and the share of calendar quarters in which it lies between 0.8 and 1.2 falls from 64% to 57%, because in calm quarters that portfolio was already at 1 or below. Random and index portfolios hardly change: with a long history their bias moves by at most 0.002 over the whole test and 0.01 in any period; in a model's first year the equal-weighted portfolio moves by up to 0.02 and random long-short portfolios by 0.002. `eigen_scale=1.4`, the scaling the USE4 notes report as removing the bias of eigenfactors fully (USE4 itself applies the unscaled adjustment), was no better than 1 here (first year: bias 0.96, QLIKE 1.50 against 1.48), so 1 is the default. The eigenfactor portfolios stay under-predicted by about a tenth: on real stocks half of their predicted variance is the specific risk of the pure factor portfolios, which this adjustment does not touch. These figures come from one market and one set of factors; with more factors the adjustment matters longer (finer industries are measured in the next section), so run the scorecard by period on your own panel.

#### Finer Industries, Countries & Thin Groups (`fold_thin_groups`, `country_col`)

Every label of `industry_col` becomes a factor, estimated each day from the stocks that carry it. Finer industries describe the risk inside a sector, but only as long as enough stocks stand behind each of them: a factor estimated from three stocks is mostly their specific returns, which is why the Barra models avoid thin industries. `fold_thin_groups` keeps the labels with enough stocks and folds the others point in time:

- the labels are reviewed on the first date of the panel and then once a year (`review_months`); a review decides the labels until the next one, so folding a longer panel never changes earlier dates;
- a label gets a factor of its own with `min_names` stocks of the estimation universe (10 by default) and keeps it down to `min_keep` (5), so a label near the limit does not appear and disappear every year;
- the stocks of the other labels are pooled by `parent_col` under `"<parent>: other"` (the rest of their sector). The parent is read stock by stock, so the fine classification need not be nested in the coarse one. A pool that is itself too small joins the kept label with the most stocks of the same parent, or the common label `"Other"`;
- nothing is tied to one classification or one market: labels and parents are columns of the panel. Without `parent_col` the thin labels (small countries, for example) go to `"Other"` directly.

```python
from factorlab.data.sources import KenFrenchLibrary, sic_to_industry
from factorlab.risk import FactorRiskModel, fold_thin_groups

# 49 Fama-French industries from the SIC code, folded into the rest of their sector where they are thin
panel["ff49"] = sic_to_industry(panel["sic"], definitions=KenFrenchLibrary().industry_definitions(49))
panel["industry49"], decisions = fold_thin_groups(panel, "ff49", parent_col="industry", min_names=10,
                                                  universe_col="in_universe", return_table=True)
model = FactorRiskModel(styles, industry_col="industry49", weight_col="mkt_cap", universe_col="in_universe").fit(panel)

# a universe that spans several countries: a second group of 0/1 factors next to the industries
panel["country_group"] = fold_thin_groups(panel, "country", min_names=5, universe_col="in_universe")
world = FactorRiskModel(styles, industry_col="sector", country_col="country_group", weight_col="mkt_cap",
                        min_assets=40).fit(panel)        # the default, 3 x factors, can exceed a small universe
world.decompose(weights, date)["group_contribution"]     # market / industry / country / style / specific
```

What finer industries change on real prices: the S&P 500 panel of section 7.5 with eight styles, one-day forecasts on 2,752 days from 2016 to December 2026, each model with three years of history at the start. "Industry against its sector" is the cap-weighted portfolio of one of the 49 industries minus the cap-weighted portfolio of its sector, the bet a sector model cannot see; 16 of them have 10 stocks or more and 8 have 5 to 9. A bias statistic of 1.00 is calibrated, above 1 the risk was under-predicted; a lower QLIKE is better.

| Industries | Industry factors on a day | Industry against its sector, 10 stocks or more: bias | QLIKE | 5 to 9 stocks: bias | Min-variance bias | QLIKE | Realised volatility | Least risky eigenfactors, QLIKE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 sectors (Fama-French 12) | 12 | 1.35 | 1.80 | 1.26 | 0.97 | 1.55 | 12.20% | 1.43 |
| 17 industries, folded at 10 stocks | 13 to 14 | 1.22 | 1.68 | 1.10 | 0.97 | 1.50 | 12.06% | 1.48 |
| 30 industries, folded at 10 | 18 to 19 | 1.20 | 1.70 | 1.14 | 0.98 | 1.52 | 12.07% | 1.45 |
| 49 industries, folded at 15 | 19 to 22 | 1.07 | 1.57 | 1.24 | 0.99 | 1.49 | 12.05% | 1.46 |
| **49 industries, folded at 10** | 23 to 24 | 1.03 | 1.55 | 1.17 | 1.00 | 1.47 | 11.99% | 1.44 |
| 49 industries, folded at 6 | 28 to 30 | 1.02 | 1.54 | 1.03 | 1.00 | 1.53 | 12.04% | 1.47 |
| 49 industries, not folded | 44 to 47 | 1.02 | 1.54 | 1.03 | 0.99 | 1.54 | 12.12% | 1.53 |

- **Inside sectors.** With 12 sectors the risk of an industry bet inside a sector is under-predicted by a third (1.23 to 1.56 in every period), and only 3 of the 16 large portfolios have a bias between 0.8 and 1.2. With the 49 industries folded at 10 stocks all 16 do (overall 1.03; 0.97 to 1.04 in calm periods, 1.20 in the Covid crash and 1.13 in the tariff shock of April 2025, when every forecast is too low).
- **The optimized portfolio.** The minimum-variance portfolio gets a little less risky (11.99% against 12.20%) and its forecast better (QLIKE 1.47 against 1.55). Random and index portfolios do not change (bias within 0.002 of the sector model's): their industry bets inside sectors are small.
- **Folding.** Without folding the 49 industries give 44 to 47 factors, 19 of them with fewer than 5 stocks in a typical year. That adds nothing over folding at 6, and over folding at 10 only for the industries of 5 to 9 stocks (1.03 against 1.17), and it costs on the tests an optimizer depends on (minimum-variance QLIKE 1.54 against 1.47, least risky eigenfactors 1.53 against 1.44). Folding at 10 gave the best minimum-variance portfolio on this panel and is the default. At 6 the industries of 5 to 9 stocks are calibrated as well, with a worse minimum-variance forecast (QLIKE 1.53); at 15 the industries with 10 to 14 stocks lose their factor and the bias inside sectors rises to 1.07.
- **A young model.** In the first year of forecasts of a model that starts with about 75 days of history (eight start dates, 2014 to 2025) finer industries bring nothing to the minimum-variance tests yet: bias 0.96 against 0.97, QLIKE 1.46 against 1.44, the same realised volatility. With a short history start coarse.
- **Not free in general.** On simulated markets where every finer industry has a true factor, the minimum-variance portfolio built on 34 factors was riskier than the one built on the 6 sectors in 16 of 16 seeds (15.7% against 15.4% on average): every factor adds correlations to estimate, and an optimizer trades on their errors. Folding gave back half of it (section 7.7). Real industries inside a sector differ more than the simulated ones, which is why the finer model wins on the S&P 500; on another universe run the scorecard first.

These figures come from one index and one classification by SIC code. Country factors are tested on simulated markets only so far (section 7.7): without them the risk of a country against the market was under-predicted by 23% to 40% on 20 seeds, with them the bias was 0.99 to 1.04.

#### How Many Factors a Universe Carries (`size_factor_structure`, `style_stability`)

Every factor return is estimated from one day's cross-section of stocks, so the number of stocks sets the number of factors. `size_factor_structure` applies one rule to any universe, 20 stocks or 500, and says what it chose and what it left out:

```python
from factorlab.risk import FactorRiskModel, size_factor_structure
from factorlab.risk.characteristics import style_characteristics

styles = style_characteristics(panel)
structure = size_factor_structure(panel, styles, industry_col="sector", country_col="country", weight_col="mkt_cap")
structure.describe()                    # "market, 4 industries, 5 countries, 8 styles"
structure.left_out["reversal"]          # "unstable: its values a month apart correlate 0.02 across stocks, below 0.80"

risk_panel, chosen = structure.apply(panel, styles)      # the style columns and the pooled labels; the model's arguments
model = FactorRiskModel(**chosen, weight_col="mkt_cap").fit(risk_panel)
```

- **Budget.** One free regression parameter per three stocks (`names_per_factor`). The stocks are those a day's regression can use, the median of the last year: a return, membership of `universe_col` and, when capitalizations are known for at least half of them, a capitalization. The market comes first.
- **Groups.** An industry or a country with five stocks (`min_group_names`) is a factor and the others are pooled, point in time (`fold_thin_groups`). A column in which a single label is left gives no factor, because it would repeat the market, and when the labels need more parameters than there is room for, countries go before industries.
- **Styles.** What is left goes to the style characteristics in the order of `STYLE_PRIORITY`: how often the return of each was significant on S&P 500 stocks from 2016 to 2026 with all of them in the model. A style has to be known for four stocks in five on the dates that are checked (by default the middle of the history and the latest date), and its values a month apart have to correlate at least 0.80 across stocks (`style_stability`; the Barra USE4 notes call a factor below 0.80 too unstable to use). The second rule leaves out the 21-day reversal, whose exposures turn over within the month.
- **What comes out.** 20 stocks carry the market and five styles, 50 stocks sixteen parameters, and the S&P 500 everything it is offered but the reversal. `min_assets` is 2.5 stocks per parameter. Fewer than six stocks leave room for the market alone; the caller decides whether that is a model worth fitting.
- **What it returns.** A `FactorStructure`: the styles, the pooled labels by date, the counts behind the budget, the coverage and stability of every characteristic, and `left_out`, one sentence for every group and characteristic that is not a factor. `use_styles` takes a list of styles as given and `check_dates` and `stability_until` let a backtest choose with the data it had at the time.

**Why not more factors.** A regression of 20 returns on 13 exposures leaves seven degrees of freedom. Its residuals carry a third of the variance of the specific returns behind them (the mean leverage is 13/20), and its factor returns are to a large part the specific returns of a few stocks. The model corrects for both on average: it divides squared residuals by one minus the leverage (`dof_adjust`) and takes the sampling error off the factor covariance. But a correction of that size multiplies the noise with the signal, the leverage is capped at 0.9 and the sampling-error correction is bounded, so what is left is a covariance with thirteen factors' worth of estimation error in it. A portfolio that an optimizer builds on such a model sits where the errors are, and its risk comes out too low; on real prices the risk of plain long-only portfolios came out too high as well.

Measured on the model of the daily alpha example (section 7.8), which until December 2026 gave its risk model 0.68 parameters per stock, the styles in the order of the catalogue: 13 parameters for its 20 US stocks, where the rule gives 6 (the market, beta, momentum, size, leverage and residual volatility or long-term reversal). The example's own function before and after, on the S&P 500 panel of section 7.5 cut down to its 20 stocks, one-day forecasts with the library defaults. A cell is the bias statistic with 13 and with 6 parameters, then the QLIKE of 6 less that of 13 with the t-statistic of the difference by date:

| Test portfolio | 2024 to Dec 2026 (739 days) | 2018 to Dec 2026 (2,248 days) |
| :--- | ---: | ---: |
| Equal-weighted | 0.898, 0.962, -0.070 (-3.6) | 0.950, 0.980, -0.029 (-3.9) |
| Capitalization-weighted | 1.017, 1.009, +0.003 (+1.0) | 1.069, 1.070, +0.002 (+0.8) |
| Long-only, the 8 stocks with the highest momentum, equal weights | 0.927, 1.001, -0.072 (-2.9) | 0.975, 1.008, -0.025 (-3.1) |
| The same less the capitalization-weighted universe (tracking error) | 0.945, 1.028, -0.097 (-2.9) | 1.006, 0.967, -0.066 (-3.1) |
| 100 random long-only | 0.907, 0.965, -0.059 (-3.5) | 0.951, 0.979, -0.024 (-3.7) |
| 100 random long-short | 0.970, 0.997, -0.047 (-3.7) | 1.005, 0.997, -0.025 (-3.1) |
| 50 optimized (unit exposure to a random alpha at minimum predicted risk) | 1.101, 0.998, -0.045 (-1.6) | 1.059, 1.020, -0.047 (-3.2) |
| Minimum variance | 1.117, 0.935, -0.080 (-0.9) | 1.028, 0.993, +0.007 (+0.2) |
| Mean QLIKE of the eight | 1.647, 1.589 | 1.543, 1.518 |

- **The smaller model forecasts better on seven of the eight kinds of portfolio since 2024 and on six since 2018,** and beyond chance on the long-only ones, which is what the example builds (t -2.9 to -3.9). The two that are not better are within chance (t 0.2 to 1.0). The capitalization-weighted universe is the exception because it is the market factor, whose variance is the same forecast in both models. With the model's own market variance (`market_vol=None`) the mean QLIKE falls from 1.698 to 1.641 and from 1.659 to 1.607, and the capitalization-weighted portfolio gains as well (-0.015 and -0.050).
- **The larger model errs in both directions.** The realised risk of diversified long-only portfolios was 5% to 10% below its forecast (0.898 to 0.951 for the equal-weighted and the random ones), and that of the portfolios built on the model 3% to 12% above it (1.028 to 1.117). With 6 parameters the same rows read 0.962 to 0.980 and 0.935 to 1.020.
- **Three stocks per parameter is in the flat part.** With the budget swept on the same panel, the structure chosen with the data before the first scored day, the mean QLIKE is 1.598, 1.599, 1.589, 1.585, 1.587 and 1.596 since 2024 for 10, 8, 6, 5, 4 and 2 parameters, and 1.522, 1.519, 1.515, 1.513, 1.513 and 1.519 since 2018. Two stocks per parameter cost the concentrated long-only portfolio 0.032 and 0.021 (t 2.4 and 3.8); the market and beta alone under-predict it by 8% to 11% and its tracking error by 11% to 19%.
- **With more stocks the budget matters less.** On the 50 largest index members the example's old rule gave 18 parameters and the new one gives 16, with six industries instead of three and ten styles instead of fifteen: the mean QLIKE is 1.516 and 1.514 since 2024 and 1.500 and 1.501 since 2018, and with the budget swept from two to five stocks per parameter (18 to 10 parameters) it stays within 0.008. On the 100 largest the two rules give 21 and 22 or 23 parameters and score alike with the model's own market variance (1.566 and 1.576 since 2024, 1.591 and 1.589 since 2018; one of the sixteen cells is beyond chance, the optimized portfolios since 2024 at +0.016, t 2.0). On the whole index (point-in-time members, 12 sectors) they give 27 and 26, and the one difference is the 21-day reversal: the mean QLIKE is 1.471 and 1.462 since 2018, a little better without that factor for a long-only portfolio of the 40 stocks with the highest momentum and for its tracking error (-0.007 and -0.016, t -2.1 and -3.5) and within chance elsewhere.
- **Limits.** One index and survivors: the 20 stocks were chosen today and the 50 and 100 on 1 June 2022. The order of the styles comes from the S&P 500 as well. The Eurozone universe has been run on the simulated market only.

#### Risk-Model Scorecard (`evaluate_risk_model`, `compare_risk_models`)

Scores any covariance forecaster out of sample on the tests of **Paleologo (2025, ch. 5)**: the bias statistic, QLIKE (**Patton 2011**) and relative MSE of predicted volatility on equal-weighted, cap-weighted, custom and random long-only and long-short portfolios, plus two tests of the precision matrix an optimizer uses: the realised volatility and bias of the minimum-variance portfolio built from the forecast (**Engle & Colacito 2006**) and the Mahalanobis distance of realised returns. For a factor model it also scores eigenfactor portfolios (**Menchero, Wang & Orr 2012**): the pure factor portfolios combined along the eigenvectors of the factor covariance, in thirds by predicted factor risk. `eigenfactors_low` holds the hedged combinations an optimizer prefers; a bias above 1 there means their risk is under-predicted even when every single factor is forecast well. `RollingCovariance` wraps any `RiskMetrics` estimator so that sample-based forecasts can be scored next to a `FactorRiskModel`. The cross-sectional $R^2$ is not part of the scorecard, because it rises with every added factor.

```python
from factorlab.risk import RollingCovariance, compare_risk_models

returns = panel["ret"].unstack()
table = compare_risk_models(
    {"factor model": model, "Ledoit-Wolf": RollingCovariance(returns, "ledoit_wolf", window=504)},
    returns, start="2022-01-03", caps=panel["mkt_cap"].unstack(),
)
table["bias"].unstack("test")        # 1.0 is calibrated; above 1 the risk was under-predicted
table.attrs["precision"]             # minimum-variance realised volatility and bias, Mahalanobis distance
```

A bias statistic pooled over a volatility shock can hide errors that offset each other (too low in the shock, too high after it), so score calm and stressed periods separately. `periods` does it in one pass over the forecasts:

```python
table = compare_risk_models(
    models, returns, start="2015-12-31", caps=caps,
    periods={"Covid crash": ("2020-02-20", "2020-04-30"), "2022": ("2022-01-03", "2022-12-30"),
             "calm": [("2015-12-31", "2020-02-19"), ("2023-01-03", None)]},      # a period may have several spans
)
table["bias"].unstack("period")      # index (model, test); the column "all" is the whole test
```

Period bounds are forecast dates, both included. On the S&P 500 the factor model's bias statistic for the cap-weighted index is 0.97 over 2016 to 2026, made of 2.2 in the Covid crash and 0.7 in the twenty months after it (section 7.5).

Two scorecards can differ by chance: a QLIKE of 1.42 against 1.43 says nothing until the difference is set against its own variability. `baseline` names the model the others are tested against, date by date on the same portfolios (**Diebold & Mariano 1995**):

```python
table = compare_risk_models(models, returns, baseline="factor model", start="2015-12-31", caps=caps, step=1, horizon=21)
table[["qlike", "qlike_diff", "qlike_t"]]      # QLIKE less the baseline's (negative: better) and the t-statistic of the difference
table.attrs["precision"][["min_variance_var_ratio", "min_variance_var_t"]]   # realised variance of each model's own
                                                                             # minimum-variance portfolio over the baseline's

card = evaluate_risk_model(model, returns, by_date=True, start="2015-12-31", caps=caps)   # scored once, kept,
compare_risk_models({"factor model": card, "other": other_card}, baseline="factor model") # and compared later
```

Losses of neighbouring dates are correlated, and those of overlapping forecasts (`step < horizon`) much more, so the variance of the mean difference is a Newey-West one, with `floor(4 (n / 100)^(2/9))` lags (**Newey & West 1994**) plus twice the number of later forecasts each forecast overlaps with; `test_lags` sets it by hand. Scoring a 21-day forecast from every date instead of once a month uses 21 times the forecasts and nothing like 21 times the information, and without the lags the t-statistic would claim it does. With `periods` the test is made in every period. `evaluate_risk_model(by_date=True)` returns the figures behind the test: the QLIKE, squared return and predicted variance of every test on every forecast date. A scorecard made that way can be passed to `compare_risk_models` in place of its model, so models can be fitted and scored one at a time, or in separate processes. A t-statistic beyond about 2 is unlikely to be chance for one comparison; a table with a hundred cells holds a handful of them by chance alone.

#### Tests of the USE4 Notes (`rolling=`, `n_optimized=`, `evaluate_factor_forecasts`, `evaluate_specific_risk`, `evaluate_predicted_beta`)

A bias statistic over a whole test averages the months in which risk was under-predicted with those in which it was over-predicted. The **USE4 Methodology Notes (Menchero, Orr & Wang 2011, appendix A)** therefore compute it on rolling 12-month windows and summarize the windows by their mean absolute deviation from 1, the **MRAD**: 0.17 for a perfect forecast of normal monthly returns, with nine windows in ten between about 0.65 and 1.34. `rolling=` adds this to the scorecard for a window of any length, and `calibrated_bias` gives the figures a perfect forecast would show, exactly for normal returns and by simulation for fat tails:

```python
from factorlab.risk import calibrated_bias, evaluate_risk_model

card = evaluate_risk_model(model, returns, start="2015-12-31", caps=caps, rolling=252, n_optimized=100)
card[["bias", "mrad", "rolling_bias_min", "rolling_bias_max"]]     # one row per test portfolio
card.attrs["rolling"]                     # mean, 5th and 95th percentile of the rolling statistics, by date
calibrated_bias(252)["mrad"]              # 0.036: a perfect forecast of normal returns, windows of 252 days
calibrated_bias(12, kurtosis=4)["mrad"]   # 0.19: twelve monthly returns with fat tails (0.17 when normal)
```

With `periods`, a window counts in a period when all its forecasts fall inside it. `rolling_bias_statistics` does the same for any table of standardized returns. `n_optimized` adds the test portfolios of section 4.2 of the notes (row `optimized`): each has the least predicted risk for one unit of a random alpha. They are the portfolios an optimizer builds, so they test a covariance where its errors cost most, without the low-volatility tilt of the single minimum-variance portfolio.

Three more functions score the parts of a factor model one by one, and the betas that any covariance implies:

| Function | What it scores | How to read it |
| :--- | :--- | :--- |
| `evaluate_factor_forecasts(model, returns)` | Every factor on its pure factor portfolio (factor and specific risk together), and the long-short pairs of industry and of country factors, whose risk is mostly a correlation (notes, section 3.1) | A bias statistic far from 1 on one row names the factor whose volatility forecast is off. `.attrs["groups"]` averages by group |
| `evaluate_specific_risk(model)` | Each specific return over the specific volatility predicted the day before, by decile of that prediction (notes, section 5), by any other sort (`by=caps`, `bins=`), equal- or capitalization-weighted | Falling from the first decile to the last: the shrinkage of specific volatilities is too weak; rising: too strong. `bias_robust` far below `bias`: the tails are fat |
| `evaluate_predicted_beta(models, returns)` | The betas a covariance implies against the betas realised over the next `horizon` bars, for one model or several on the same stocks and dates (**Rosenberg & Guy 1976**; **Sheikh 1996**) | Slope of realised on predicted betas below 1: betas fitted to noise; above 1: too close together. `error` is the error beyond the sampling noise of a realised beta |

```python
from factorlab.risk import RollingCovariance, evaluate_factor_forecasts, evaluate_predicted_beta, evaluate_specific_risk

factors = evaluate_factor_forecasts(model, returns, start="2015-12-31", rolling=252)
factors.attrs["groups"]                   # market, industry, style, all factors, industry pairs
specific = evaluate_specific_risk(model, start="2016-01-04", universe=members, rolling=252)
young = evaluate_specific_risk(model, by=model.specific_returns_.notna().cumsum(), bins=[0, 60, 252, np.inf])
betas = evaluate_predicted_beta(
    {"factor model": model, "historical": RollingCovariance(returns, "covariance", window=252)},
    returns, caps=caps, horizon=63,
)
betas[["slope", "slope_weighted", "error", "error_weighted"]]
```

`evaluate_specific_risk` reads `model.standardized_specific_returns()`: every specific return divided by the forecast of the day before and corrected for the part of the return that the day's regression fitted away (the stock's leverage), so that the test stays fair in a small universe; `model.specific_variances()` gives the forecasts themselves. `evaluate_predicted_beta` reports each figure twice. `slope` and `error` count every window the same; `slope_weighted` and `error_weighted` weight a window by the variance of the benchmark over it, which is the weight that window has in a covariance and in the loss of a hedge. The two differ when the betas of stocks move closer together on the days the market moves most, and on real prices they do (section 7.5).

On simulated markets, where the truth is known, each test gives the known answer (`tests/test_risk_bias_tests.py`). `calibrated_bias` returns the figures quoted in the notes. Through a volatility shock a rolling sample covariance has rolling bias statistics below 0.75 and above 1.5, which its pooled figure averages away. Portfolios optimized on a 250-day sample covariance of 130 stocks come out above 1.4 while random long-short portfolios stay below 1.15. Without the sampling-error correction of the factor covariance the industry factors read 0.80 to 0.84, because the noise of estimated factor returns is counted twice. Specific risk without shrinkage falls across the deciles and with too much shrinkage rises, while the overall figure stays at 1.00. The true covariance predicts betas with an error of 0.03; betas measured on 63 days have an error of 0.30 and a slope of 0.14.

#### The Market Factor's Own Volatility Forecast (`market_vol`, `horizon`, `GarchVolatility`)

The regime adjustment is one multiplier for all factors, and the level of market volatility does not move with the level of the others. With the market factor's variance estimated like every other factor's, the capitalization-weighted index of the S&P 500, which is almost only the market factor, was under-predicted twice over in the Covid crash, and in the twenty months after it its realised risk was 29% below the forecast, while long-short portfolios, in which the market cancels, read 1.39 and 0.96 (section 7.5). The **Barra Risk Model Handbook** treats the market on its own for this reason: a GARCH(1,1) model is fitted to the market's returns, and the factor covariance is scaled so that the market's variance equals the forecast. `market_vol` does this for the model's market factor, and since December 2026 it is what the model does unless told otherwise:

```python
from factorlab.risk import FactorRiskModel, GarchVolatility

settings = dict(style_factors=styles, industry_col="industry", weight_col="mkt_cap", universe_col="in_universe")
model = FactorRiskModel(**settings).fit(panel)   # market_vol="auto": "garch" for a model with a market factor
model.market_vol_.parameters_              # alpha, beta, persistence and long-run variance at every estimation date
model.regime_multiplier_["market"]         # the market factor's variance over its unadjusted estimate, next to "factor"

month = FactorRiskModel(**settings, horizon=21).fit(panel)
month.covariance(date) * 21                # per bar, averaged over the next 21 bars: times 21 for the month

FactorRiskModel(**settings, market_vol="gjr")                                        # a fall raises the variance more than a rise
FactorRiskModel(**settings, market_vol=GarchVolatility(min_obs=504, refit_every=5))  # other settings, or a forecaster of your own
FactorRiskModel(**settings, market_vol=None)                                         # the market factor's own exponentially weighted variance: the default until December 2026
```

| Step | Method |
| :--- | :--- |
| **Forecast** | GARCH(1,1) (**Bollerslev 1986**) of the market factor's returns, by Gaussian quasi maximum likelihood with variance targeting (**Engle & Mezrich 1996**): the long-run variance is the mean squared return so far, and two numbers are estimated, the persistence and the share of it that the latest return carries. It is made out of sample: a first estimate after 252 returns, a new one every 21 bars on all returns so far, and a forecast that reads no later return. Dates before the first estimate keep the model's own variance. `"gjr"` adds the asymmetric term of **Glosten, Jagannathan & Runkle (1993)**. GARCH(1,1) is the benchmark that richer volatility models rarely beat out of sample (**Hansen & Lunde 2005**). |
| **Scaling** | $\mathbf{F}' = \mathbf{F} + (v - F_{mm})\,\boldsymbol{\beta}\boldsymbol{\beta}^{\top}$ with $\boldsymbol{\beta} = \mathbf{F}_{\cdot m} / F_{mm}$: the handbook's scaling, written for a model with an explicit market factor $m$. The market factor's variance becomes the forecast $v$, every other factor keeps its sensitivity to the market factor, and what that sensitivity does not explain keeps its covariance. A portfolio's predicted variance therefore changes by its squared sensitivity to the market factor times $v - F_{mm}$, and a portfolio without that sensitivity is not touched. The forecast is one of estimated factor returns, so the variance of their sampling error is taken off it and the market factor's Newey-West ratio is applied to it, as the model does with its own estimate. |
| **Horizon** | A GARCH variance returns to its long-run level $\bar\sigma^2$ at the rate of the persistence $p$, so the mean variance of the next $h$ bars is $\bar\sigma^2 + (\sigma^2_{t+1} - \bar\sigma^2)\,\frac{1 - p^h}{h\,(1 - p)}$. `horizon=h` gives the market factor this forecast; the covariance stays per bar. An exponentially weighted variance has no level to return to: its forecast for the average day of next month is its forecast for tomorrow. Only the market factor's forecast depends on `horizon`. |

`factorlab.risk.volatility` holds the same pieces for any return series: `fit_garch(returns, asymmetric=False)` returns `GarchParameters` (`alpha`, `beta`, `gamma`, `long_run_variance`, with `persistence` and `half_life`), `garch_variance` runs the recursion, `garch_horizon_variance` gives the mean variance over a horizon, and `GarchVolatility().fit(returns).forecast(horizon)` the out-of-sample forecasts. `market_vol` also accepts any object with these two methods.

**Against a known truth.** `simulate_factor_panel(market_garch=(0.12, 0.84))` draws the market factor from a GARCH process and returns its variance date by date (`truth["market_variance"]`). On 32 such markets of 1,300 days and 100 stocks the error of the market variance forecast, in logs, is 0.36 times that of the model with its own market variance, `market_vol=None` (0.20 to 0.50 by seed). That model's bias statistic of the market factor is 0.31 higher on the third of the days with the highest true variance than on the third with the lowest; with the GARCH forecast both read 1.05. Random long-short portfolios score the same to four decimals, and the realised volatility of the minimum-variance portfolio is 0.99 times that of the model without the forecast (0.93 to 1.01). After the calmer half of the days the mean variance of the following 21 bars is 21% above the one-day forecast (6% to 41% by seed) and within 1% of the forecast made with `horizon=21` on average (18% below to 16% above).

**On real prices** (S&P 500, 2016 to December 2026, one-day forecasts; section 7.5 has the tables; "instead of" compares with the model's own market variance, `market_vol=None`). The index's bias statistics on rolling 12-month windows deviate from 1 by 0.079 on average instead of 0.144, where a perfect forecast of fat-tailed returns shows 0.05 to 0.06, and run from 0.74 to 1.19 instead of 0.61 to 1.27. The Covid crash reads 1.42 instead of 2.04 and the twenty months after it 1.05 instead of 0.71. The QLIKE of the index falls from 1.81 to 1.63, lower in six of seven periods (Diebold-Mariano t-statistic -4.3 on the daily losses), and that of the minimum-variance portfolio from 1.54 to 1.44 (t -2.2). Portfolios optimized on random alphas, the least risky eigenfactors and predicted betas do not change, and random long-short portfolios only in the crash (1.33 instead of 1.39). A regime multiplier of the market factor's own, the simpler remedy, gave more level yearly windows (MRAD 0.060) and a worse forecast on every loss: QLIKE 1.73 for the index at one day and 1.19 at one month, against 1.63 and 1.08.

**Why it is the default.** Of the settings tested date by date against the model's earlier defaults, at one day and at 21 days (the subsection below and section 7.5), this was the one with a clear gain at both horizons: the QLIKE of the index falls by 0.18 at one day (t -4.4) and by 0.11 over 21 days (t -2.8), on calm dates and in the two stress periods, and no test portfolio is forecast significantly worse. It also holds where the market factor is estimated from few stocks, as in the end-to-end example (section 7.1; the stage's own settings on real prices, scored from 2024 and from 2018). On 20 US stocks the QLIKE of the equal-weighted portfolio falls by 0.10 and 0.19 (t -2.7 and -4.8), on the 50 largest stocks of the index by 0.13 and 0.20 (t -3.0 and -4.7), and on the samples from 2018 the bias statistic of the minimum-variance portfolio moves from 0.94 to 0.99 and 1.00. The cost on those samples is in the capitalization-weighted portfolio, which reads 1.07 instead of 0.99 and 0.98 while its QLIKE still falls (t -3.7 and -3.9). The long-short portfolio of a momentum score changes by -0.012 to +0.015; the last, on the 50 stocks from 2024, is the one cell of 28 that is significantly worse (t 3.0). A portfolio optimized within a tracking-error limit gains nothing: the backtest of section 7.5 realises 3.00% against its 3% limit instead of 2.97%, for the same predicted 2.94% (t 2.2 on the paired daily squares). A panel with fewer than 252 returns of the market factor has no estimate yet and keeps the model's own variance throughout, so short examples and tests are not affected.

Its limits: the evidence is one market; the year 2022 is forecast slightly worse (QLIKE 1.43 against 1.36); and the long-run variance is the mean squared return of the history so far, which a short history with a crash in it puts too high. With returns from 2018 only, the long-run volatility after the Covid crash is 23% a year against 17% with returns from 2013, and the one-month forecasts of 2021 to 2026 read a bias statistic of 0.80 on overlapping months against 0.87 with the longer history. Years picked afterwards for having no crash read below 1 for any forecast that allows for one, so the measure is the difference between the two histories, not the distance from 1: over all 2,732 overlapping months since 2016 the index reads 1.01 with the GARCH forecast and 0.98 without (section 7.5). The one-day forecasts do not lean on that level and stay calibrated. The other factors keep the model's exponentially weighted variances.

**Where it is the slower one.** With a forecast of its own the market factor no longer takes the regime multiplier, so its variance knows only what the market's own returns have shown. In the stress test of section 7.4 every volatility doubles overnight on a simulated market that had no volatility clustering before: the estimates made before the shock have nothing to react with (a weight of 0.00 to 0.08 on the latest squared return, 0.02 in the median seed), and over 12 seeds the bias statistic of the capitalization-weighted portfolio is 1.49 in the shock against 1.19 with `market_vol=None`, higher in every seed. After the shock it is 0.90 against 0.75, better in every seed, and over the whole test the two QLIKE are equal (t 0.3 on average). Give the simulated market the clustering of a real one (`market_garch=(0.12, 0.84)`; the weight is then estimated at 0.13 in the median seed) and the same shock reads 1.24 against 1.18, the months after it 0.92 against 0.73, and the QLIKE of the whole test is the lower one with the forecast (t -2.4 on average). On the S&P 500 the weight on the latest squared return is 0.14 to 0.23, and the Covid crash reads 1.42 with the forecast and 2.04 without. A market factor whose history is short and calm is the case to check: score `market_vol=None` beside the default (`compare_risk_models(baseline=...)`).

#### Serial Correlation & the Parameter Values of USE4 (`nw_lags`, `corr_nw_lags`, `specific_nw_lags`, `specific_nw_half_life`)

USE4 predicts risk a month ahead from daily returns, so it adds what serial correlation contributes over the holding period: Newey-West lags (**Newey & West 1987**) on factor volatilities, on factor correlations and on specific volatilities, each with a number of lags of its own. With $L$ lags a variance is that of a return over $L + 1$ bars, per bar, $\sigma^2\,\big[1 + 2\sum_{l=1}^{L}\big(1 - \tfrac{l}{L+1}\big)\rho_l\big]$ with $\rho_l$ the autocorrelation at lag $l$: returns that trend add risk over a holding period, returns that revert take some off. The model has every one of these settings, and the values of the notes can be set side by side with its own:

```python
use4s = FactorRiskModel(
    **settings,
    vol_half_life=84, nw_lags=5,                  # factor volatilities: 5 lags
    corr_half_life=504, corr_nw_lags=2,           # factor correlations: 2 lags
    regime_half_life=42,
    specific_half_life=84, specific_nw_lags=5,    # specific volatilities: 5 lags,
    specific_nw_half_life=252,                    # their autocorrelations measured over a longer history
).fit(panel)
```

| USE4 Methodology Notes, tables 4.1 and 5.1 | USE4S | USE4L | Argument | Library default |
| :--- | ---: | ---: | :--- | ---: |
| Factor volatility half-life | 84 | 252 | `vol_half_life` | 84 |
| Newey-West volatility lags | 5 | 5 | `nw_lags` | 0 |
| Factor correlation half-life | 504 | 504 | `corr_half_life` | 252 |
| Newey-West correlation lags | 2 | 2 | `corr_nw_lags` | `nw_lags` |
| Volatility regime adjustment half-life | 42 | 168 | `regime_half_life` | 21 |
| Specific volatility half-life | 84 | 252 | `specific_half_life` | 84 |
| Newey-West auto-correlation lags | 5 | 5 | `specific_nw_lags` | `nw_lags` |
| Newey-West auto-correlation half-life | 252 | 252 | `specific_nw_half_life` | `specific_half_life` |
| Bayesian shrinkage parameter | 0.1 | 0.1 | `specific_shrinkage` | 0.1 |

How the lags enter:

- **The forecast only.** Regression weights and the sampling-error correction of the factor returns use the specific variances of one bar, with or without lags. `pure_factor_portfolios` therefore reproduces the factor returns in every setting, `regression_weights="inv_specific_var"` included (it did not there: the portfolios were built from the variances of the second pass, the regressions weighted by those of the first).
- **The regime adjustment measures one bar.** It compares the return of one bar with the variance predicted for one bar, "after removing adjustments for serial correlation" in the words of the notes (sections 4.3 and 5.3). Until December 2026 it compared it with the variance that included the lags, found every forecast off by the serial correlation of the average factor or stock, and scaled the correction away. On simulated markets whose specific returns have an autocorrelation of -0.2 (`simulate_factor_panel(specific_autocorr=-0.2)`, 6 seeds), five lags left the specific variances at 0.98 to 1.03 times those of the model without lags, with a multiplier of 1.39 to 1.47. They are now 0.70 to 0.73 times as large, against 0.71 in truth, and the multiplier is the one of the model without lags. Forecasts of a model with lags change with this correction (the one exception is lags on the factors alone, `specific_nw_lags=0`, without a regime adjustment); those of a model without lags are unchanged, element by element.
- **Specific risk.** Serial correlation enters as a multiple of each stock's variance of one bar: its Newey-West variance over its variance without lags, not below 0.25. Five autocorrelations of one stock over a few months are mostly noise, so the multiple can be measured over a longer half-life than the variance (`specific_nw_half_life`; the notes use 252 days against 84). On the same simulated markets that gives the same correction on average with a third less scatter from stock to stock and day to day (0.11 to 0.12 in logs against 0.16 to 0.17). A stock with a short history gets the median multiple for the part of its variance that a stand-in supplies.

`simulate_factor_panel(factor_autocorr=..., specific_autocorr=...)` gives the factor or the specific returns a first-order autocorrelation and leaves the variance of one bar as it was, so a forecast for several bars has a known answer (`tests/test_factor_risk_serial.py`): with an autocorrelation of 0.3 in the factor returns, five lags multiply the factor variances by 1.42 to 1.76 over 32 seeds, against 1.65 in truth; with -0.2 in the specific returns, the bias statistic of random long-short portfolios over six bars is 0.86 without lags (0.84 to 0.88) and 1.00 with them (0.98 to 1.02).

**On real prices** (S&P 500, 2016 to December 2026; section 7.5 has the table). There is little serial correlation for the lags to pick up: over the 2,752 scored days five lags would put a multiple of 0.91 on the variance of the market factor, 1.02 on average on those of the industries and of the styles, and 0.99 on specific variances, with a standard error of 0.05 for a single factor. Tested date by date, the lags of the notes on the factors improve the forecast of the index for a model whose market factor has only its own variance (QLIKE -0.05 at one day, t -4.6: the market factor reverts from one day to the next after a shock) and of nothing else. The GARCH forecast of the market factor, the default, improves it four times as much, and beside that forecast the lags make the index slightly worse (+0.016, t 2.0). Lags on specific risk raise the bias statistic of optimized portfolios from 1.02 to 1.05. The sets USE4S and USE4L as a whole are significantly worse than the defaults for one-day forecasts of long-short and of optimized portfolios (QLIKE +0.011 and +0.039 for the long-short ones, t 4.4 and 3.4), and over a month they differ from the defaults by no more than chance gives in a table of that size. So these settings stay: no lags, half-lives of 84 and 252 days, and 21 days for the regime adjustment.

**The horizon.** `horizon` moves only the market factor's GARCH forecast. Letting the variances of the other factors return to a long-run level over the month was tried on the same panel before this was settled: for the industries the QLIKE against the realised variance of the next 21 days fell by 0.011 on 0.170 at best (t -2.7), for the styles it did not fall, and the reversal factor got worse. That is no case for a second mechanism. For a monthly horizon and a portfolio that is optimized, the lags are the setting to try: over 21 days the minimum-variance portfolio of the model with `nw_lags=5, corr_nw_lags=2, specific_nw_lags=0` realised 6% less variance than that of the defaults (t -1.0, so the sign is the one theory predicts and the amount is within chance on eleven years).

#### Short Histories & Missing Exposures (`specific_structural`, `missing_exposures`)

A stock that has just been listed has no returns to measure its specific variance on, and no value yet for the characteristics that need returns: a beta, a residual volatility or a momentum takes months of them. The USE4 notes have a rule for each case (**Menchero, Orr & Wang 2011**, sections 5.1 and 2.2), and the model has both:

| Setting | What a stock gets |
| :--- | :--- |
| `specific_structural=True` (default) | For a short history, the **structural specific variance** of the notes. Each day the logarithm of the specific volatility of the stocks with a full history (`specific_min_obs` returns, 60 by default) is regressed on their factor exposures and on the logarithm of their capitalization, with the weights of the factor regressions. A young stock gets the value fitted to its own exposures, from a regression on the styles it has a value for, and the fitted variances are scaled so that those of the stocks in the regression add up to their own (the constant $E_0$ of the notes). To that is added the **risk of the factors the stock has no exposure to yet**: the factor covariance of the missing styles times the cross-sectional second moments of what the value in their place leaves unexplained. The stock's own variance takes over with a weight of $h/(h+40)$ after $h$ returns, scaled to reach 1 at 252. |
| `specific_structural=False` | The rule until December 2026: the median variance of the stock's size decile, replaced by the stock's own in a straight line over `specific_min_obs` returns. |
| `missing_exposures="zero"` (default) | For a style without a value, the neutral exposure: the mean of the estimation universe. |
| `missing_exposures="fit"` | The data replacement of the notes: the value fitted from the stock's industry and size, which is the mean standardized exposure of its industry plus a common slope on the logarithm of capitalization, estimated inside industries on the estimation universe with the weights of the factor regressions. An industry with fewer than three values gives way to the whole cross-section, and a fitted value stays inside `exposure_clip`. |

```python
model = FactorRiskModel(**settings).fit(panel)                                # structural specific risk, neutral exposures
fitted = FactorRiskModel(**settings, missing_exposures="fit").fit(panel)      # and fitted values for missing exposures
earlier = FactorRiskModel(**settings, specific_structural=False).fit(panel)   # the rule of earlier versions; with market_vol=None too, their model element by element
```

**What was wrong with the old rule.** Two things of about the same size, measured on the S&P 500 (section 7.5). The median of a size decile is a low stand-in, because specific variances are skewed to the right: scored against the median forecast of their size decile, the stocks with a year of returns have a bias statistic of 1.16 where their own forecasts give 1.06. And a stock listed last week has no exposure to the styles that need returns, so the regressions cannot explain what those factors do to it, and that part of its return stays in its specific return: squared, the specific returns of a stock without its return-based exposures are 1.29 times those of the same stock on the same days with them. The stocks whose histories set a stand-in have their exposures, so no stand-in built from their specific variances contains that part. The structural regression answers the first point: its fitted variances are scaled to the mean of the stocks it is fitted on, and it reads a stock's exposures and size where the median reads its size alone. The second term answers the other: the model computes the part from what it has, the factor covariance and the spread of the exposures across stocks, and takes it off again as the stock's own history, which contains it, gains weight. One difference from the notes: their blending parameter also falls for stocks with missing returns or fat-tailed specific returns, by a rule they do not give. Here only the length of the history counts.

**The change is confined to short histories:**

- Factor returns, specific returns and the factor covariance are identical under both settings of `specific_structural`. The first pass, whose variances weight the regressions and the sampling-error correction, always uses the old rule.
- The regime adjustment of specific risk is read from the stocks whose forecast is all their own history (a year of returns, or as many as the model itself has), when at least 30 of them have a return on the day; when there are fewer, from every stock, each against its whole forecast. What a stand-in gets wrong about one young stock is no news about the volatility regime, and with capitalization weights the return of one large young stock would otherwise move the specific risk of every other. The notes take every stock (equation 5.10); among the thousands of stocks of USE4 the young ones have little weight. In the simulated markets of the tests, where a stock listed late can hold a tenth of the capitalization, the multiplier of the old rule strays by up to 44% from the one read from those stocks alone. Three ways of letting young stocks count were measured and dropped: over 21 seeds the stocks with a year of returns have a bias statistic of 1.004 with this rule, the same as in a market with no late listing, and 1.013 to 1.015 with the three others.
- A stock with a year of returns keeps its variance: to the last digit before the two steps that look across stocks, the regime adjustment and the shrinkage towards the mean of its size decile. Through those two, 0.05% of its variance changes on average on the S&P 500 panel (more than 0.36% for one stock-day in a hundred), and the regime multiplier stays within 0.4% of the old rule's on every day.
- A stock as old as the model keeps its own variance. A panel in which every stock starts on the first day gives the forecasts it gave before, and so does a model's first year: with panels that start at eight dates on the S&P 500, the bias statistics of all six kinds of test portfolio are the same to the third decimal.
- A universe too small for the regression (fewer than 30 stocks with a full history, or fewer than three for each factor in it) keeps the old rule to the last digit.
- With `specific_structural=False` the model is that of the previous version element by element, at the same `market_vol`: the market factor's forecast is the other default that changed in December 2026, so the default model of before is `specific_structural=False, market_vol=None` (63 arrays compared: seven simulated configurations, and the S&P 500 panel with and without a GARCH market factor and lags).

**On simulated markets**, where exposures and specific volatilities are known (`tests/test_factor_risk_short_history.py`). `simulate_factor_panel(style_structure=...)` ties a share of every characteristic to the stock's industry and size, and `specific_vol_style=...` makes specific volatility rise with the first style. With 300 stocks of which 60 are listed late and have no style characteristic for their first 100 bars (12 seeds), the bias statistic of their first 19 specific returns is 1.33 under the old rule (1.24 to 1.45) and 0.96 under the new one (0.92 to 1.01); for returns 20 to 59 it is 1.13 and 0.98. A fitted exposure lies at a third of zero's mean squared distance from the true one when 60% of a characteristic comes from industry and size (0.26 to 0.42), and is no better than zero and hardly worse when none does (0.97 to 1.08). When specific volatility rises with a style, the error of the structural volatility over a stock's first nine returns is a quarter smaller, in logs, than that of the median of its size decile (0.39 against 0.51).

**On real prices** (S&P 500, every stock listed late on purpose, 2,000 listings; section 7.5 has the tables). The bias statistic of specific risk is 1.03 in a stock's first five returns and 0.99 in the next fifteen, against 1.23 and 1.13 under the old rule, with a lower QLIKE at every length of history up to 120 returns (t -3.7 to -6.0). Total risk reads 1.01 and 0.99 against 1.13 and 1.07. Stocks with a year of returns and more read 1.040 under both rules.

**Fitted exposures stay an option.** On the same listings they are closer than zero to the exposures the stocks have with their whole history (mean squared distance 0.50 of zero's for liquidity, 0.71 to 0.85 for beta, residual volatility, momentum and reversal), and they take a third of the factor risk out of the specific returns. Tested against the default directly, they lower the QLIKE of total risk a little for the stocks listed late (by 0.003 to 0.009 through the first 120 returns, t -1.3 to -3.1) and raise it a little for the 33 stocks that really were young (by 0.005 to 0.013 between 5 and 120 returns, t 1.5 to 2.0). In a model's first year the least risky eigenfactors gained with them (QLIKE -0.018, t -2.3) and the minimum-variance portfolio did not (+0.007, t 0.8). That is mixed evidence, so `missing_exposures="zero"` remains the default.

**Limits.** The first days of a real new listing stay under-predicted: 2.2 instead of 2.8 in the first five returns of the stocks that really were young, most of them spin-offs (73 stock-days). The test lists seasoned companies late, which a new company is not, and this index takes in spin-offs, not IPOs: a universe of young companies was not tested. The weight $h/(h+40)$ and the year it runs over were chosen on this panel. And one limit is older than this change and stays: once a stock's exposures arrive, its own history still holds the factor risk that had been left in its specific returns, and its forecast runs high until the history has forgotten it. In the simulated markets of the tests, where three volatile styles arrive on the same day, the bias statistic of specific risk is 0.84 over the next 50 returns and 0.90 over the 100 after them, under both rules, against 0.99 when the exposures are known from the start. On the S&P 500 listings, where exposures arrive one after the other, nothing of it shows (1.03 between 120 and 251 returns, 1.04 for older stocks).

#### Earnings Days & Other Scheduled Events (`event_col`, `reaction_dates`, `bars_to_next_event`)

A stock's specific risk is not spread evenly over the quarter. The day the market reacts to the company's earnings release holds a large part of it, and that day is known in advance: companies announce the date weeks ahead. On the S&P 500 panel of section 7.5 (index members, 2016 to December 2026, 1.37 million stock-days, with the time of every release from the SEC's filing index) the reaction day is 1.7% of the stock-days and holds 21% of the specific variance. A stock's variance on that day is on average 21 times that of its ordinary days, and its median absolute specific return 2.7% against 0.6%. That prices move more on earnings days is one of the oldest findings of accounting research (**Beaver 1968**), the reaction has grown since 2001 (**Beaver, McNichols & Wang 2018**), and option prices show that investors expect it before each release (**Dubinsky, Johannes, Kaeck & Seeger 2019**). A commercial trading-horizon model corrects for the risk around events with option-implied volatilities (**Qontigo 2022**). Free data has no option prices. It has the calendar.

A model that does not know the calendar averages those days into all the others, and is wrong three ways. Its forecast for the reaction day has a bias statistic of 3.96: the specific return is four times the predicted volatility. Its forecasts for ordinary days are too high (0.92), because every stock's history holds its own releases. And a large reaction enters the stock's exponentially weighted variance at full weight on the day after, when the next release is a quarter away: eleven to twenty days after a release the forecasts read 0.86.

`FactorRiskModel(event_col=...)` takes a panel column with the number of bars from each date to the asset's next scheduled event, as known at the close of that date, and gives the bars around an event a forecast of their own:

| Setting | What it does |
| :--- | :--- |
| `event_col` | Name of the column: 1 when the event is the next bar, 2 the bar before that, NaN when nothing is scheduled. Default `None`: no calendar, and the model of before to the last digit. |
| `event_window=(1, 5)` | Bars before and after the event bar that get a multiplier of their own. On the S&P 500 the variance is 1.24 times an ordinary bar's the bar before a reaction and 2.47, 1.55, 1.28, 1.25 and 1.15 times on the five bars after it. |
| `event_half_life=252` | Half-life, in bars, of the weights of past events in the multipliers, which move: the reaction day's was 24.9 at the end of 2019, 15.9 at the end of 2021 and 25.7 at the end of 2025. |
| `event_shrinkage=8` | How far an asset's multiplier on the event bar follows its own past events: their ratios to the common multiplier are averaged with this many events at 1. `None`: the common multiplier for every asset. |

Two helpers build the column from what a data source gives, the time of each release, and three accessors show what the model made of it:

```python
from factorlab.data.sources.edgar import EdgarClient
from factorlab.risk import FactorRiskModel, bars_to_next_event, evaluate_specific_risk, reaction_dates

client = EdgarClient()                                                    # free; set SEC_USER_AGENT
ciks = client.resolve_ciks(panel.index.levels[1]).dropna()                # the companies of the panel
rows = []
for ticker, cik in ciks.items():
    filed = client.filings(cik, forms=["8-K"], start="2012-01-01")
    filed = filed[filed["items"].fillna("").str.contains("2.02", regex=False)]   # item 2.02: results of operations
    rows.append(filed.assign(ticker=ticker))
times = pd.concat(rows).set_index("ticker")["accepted"]                   # when each release became public, US Eastern time

days = reaction_dates(times, sessions=panel.index.levels[0])              # after the close: the next session
panel["bars_to_earnings"] = bars_to_next_event(panel.index, days)         # 1 on the bar before a reaction day
model = FactorRiskModel(event_col="bars_to_earnings", **settings).fit(panel)

model.event_multiplier_.iloc[-1]        # the common multiplier of each bar of the window, as of the last date
model.event_multipliers().iloc[-1]      # per asset: the multiple of an ordinary bar's variance inside its forecast
model.event_offsets()                   # the place of every bar in its asset's window (0: the event bar, NaN: ordinary)

# the scorecard's own test of specific risk, by place in the window (the place of the next bar is known today)
place = model.event_offsets().shift(-1).fillna(99.0)
evaluate_specific_risk(model, by=place, bins=[-1.5, -0.5, 0.5, 1.5, 5.5, 100.0])
```

The time of day matters: 41% of the releases on this panel come out after the close, and their reaction is in the next session's return, which is what `reaction_dates` works out. A history built from the releases that took place treats each of them as scheduled, which earnings releases are. A forecast for tomorrow needs the dates still to come, which a filing index cannot have and a calendar source has; `bars_to_next_event` places a date after the panel's last by business days. Any event with a date known in advance and a price reaction of its own can go in the column.

**How it works.**

- An asset's variance is the variance of its ordinary bars. The event bar stays out of it: its size differs too much from one event to the next to say anything about an ordinary bar. The other bars of the window count, each squared return divided by the multiplier of its place: a week after a release a return is still a sample of the asset's variance, only a larger one by a known factor. Leaving them out was tried first and forecast worse, the more so the longer the window (QLIKE +0.002 to +0.014 for five to twenty bars after the event bar, t 3.6 to 4.8).
- Each bar of the window has a multiplier common to all assets: the exponentially weighted mean, over past events, of the squared specific return over the variance of an ordinary bar predicted for it. A day's regression takes back part of an asset's own return (its leverage $h$), so the residual of a bar with multiplier $m$ has $(1-h)^2 m + h(1-h)$ times an ordinary bar's variance and not $m$ times; the multipliers are solved from that relation.
- On the event bar the multiplier is scaled by the asset's own history. Some companies move several times more on their release than others, year after year: on the S&P 500 the multiple inside a reaction day's forecast runs from 7.8 at the 5th percentile to 45 at the 95th, and following it lowers that day's QLIKE by a further 0.127 (t -10.4). On the other bars of the window an asset's own history forecast no better than the common multiplier, and neither did multipliers by size, by volatility or by the time of day of the release.
- The regime adjustment of specific risk is read off the bars that are not event bars. On the busiest days of an earnings season it would otherwise rise for every stock.
- The forecast of a date holds the multiplier of the bar it is made for, and with `horizon` the mean over the bars of the horizon. A model without a market factor may have a `horizon` once it has a calendar.

**What does not change.** Factor returns, specific returns, exposures and the factor covariance are those of the model without the column, element by element. A column that marks no event gives that model's specific variances exactly. A forecast uses the rows of the calendar and the returns up to its own date and nothing later: a model fitted on the panel cut at a date gives the same forecasts and multipliers up to that date.

**On simulated markets**, where the multiple of every event is known (`simulate_factor_panel(event_every=63, event_multiple=16, event_after=2, event_spread=0.5)`: every stock reports each 63 bars, with a variance 16 times an ordinary bar's on average, some stocks more and some less, and twice on the bar after; 1,000 bars, 200 stocks, 12 seeds; `tests/test_factor_risk_events.py`). Without the calendar the bias statistic is 3.57 on event bars (3.43 to 3.79), 1.26 on the bar after (1.21 to 1.30) and 0.925 on ordinary bars (0.915 to 0.935), and the variance of an ordinary bar is 24% above the true one (22 to 27%). With it the three read 1.00 (0.97 to 1.01), 1.00 (1.00 to 1.02) and 1.00 (1.00 to 1.01), and the variance of an ordinary bar is 4% above the true one (3 to 6%), against 3% for the same model on a market without events. The common multiplier of the event bar ends within 8% of the mean true multiple, the bar after reads 1.97 for a true 2 (1.84 to 2.08), the bars where nothing happens 0.95 to 1.09, and an asset's own multiplier has a correlation of 0.76 with its true one (0.70 to 0.79, in logarithms). A calendar that marks bars on which nothing happens leaves the multipliers near 1 and the forecasts where they were.

**On real prices.** The S&P 500 panel of section 7.5 with eight styles, index members from 2016 to December 2026 (2,752 days; the model starts in 2013), and 40,866 releases of 730 companies (8-K filings with item 2.02). The QLIKE is the mean over days of the mean loss of the stocks in the row, against the same model without the calendar, with a Newey-West t-statistic (10 lags):

| Place of the bar | Share of stock-days | Share of specific variance | Bias, no calendar | Bias, calendar | QLIKE (t) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| The day before the reaction | 1.7% | 1.5% | 1.043 | 1.039 | -0.014 (-1.9) |
| **The reaction day** | 1.7% | 21.3% | **3.959** | **0.999** | -13.73 (-20.5) |
| One day after | 1.7% | 2.6% | 1.328 | 1.009 | -0.194 (-7.0) |
| Two days after | 1.7% | 1.8% | 1.071 | 1.023 | +0.007 (0.9) |
| Three to five days after | 5.0% | 4.3% | 0.951 | 1.019 | -0.001 (-0.2) |
| Every other day | 88.3% | 68.6% | 0.923 | 1.026 | -0.018 (-3.8) |
| All days | 100% | 100% | 1.062 | 1.025 | **-0.222 (-14.8)** |

Nine tenths of the gain is on the reaction day, and most of the rest on ordinary days, whose forecast no longer carries the releases: it is 19% lower than without the calendar. By distance from the reaction day the forecasts without the calendar read 0.94 five to two days before, then 1.04, 3.96, 1.33, 1.07 and 0.97 up to the third day after, 0.94 on the fourth and fifth, 0.90 six to ten days after and 0.86 eleven to twenty days after; with it they stay between 1.00 and 1.06 (1.055 six to ten days after, the first days outside the window). The multiplier of the reaction day averages 21 since 2016 and moved between 15 and 26. The largest 50 stocks read 0.97 on the reaction day and the others 1.00. Standardized by its own forecast, the reaction day has thinner tails than an ordinary day (kurtosis 5.6 against 34; 1.0% of the returns beyond three standard deviations against 1.2%), and both are far from normal.

**In portfolios** (the same days; random portfolios are 100 draws of members redrawn each year, the minimum-variance portfolio is fully invested without bounds from each model's own covariance):

| Portfolio | Bias, no calendar | Bias, calendar | QLIKE (t) |
| :--- | ---: | ---: | ---: |
| The stocks whose reaction day is the next bar, equal weights | 1.93 | 1.00 | -1.564 (-7.3) |
| 5 random stocks | 1.025 | 1.008 | -0.034 (-9.5) |
| 20 random stocks, active against the index | 1.062 | 1.034 | -0.036 (-6.6) |
| 20 random stocks | 1.015 | 1.008 | -0.002 (-1.8) |
| Minimum variance | 1.008 | 1.000 | -0.030 (-4.3) |
| Cap-weighted index | 1.030 | 1.025 | -0.004 (-2.0) |
| Equal-weighted index | 1.011 | 1.011 | 0.000 (0.4) |

The gain is where specific risk is: concentrated portfolios, active risk, optimized portfolios. In an index specific risk diversifies away and so does the correction. The minimum-variance portfolio built with the calendar also realises 1.6% less variance (t -2.0): it holds less of a stock that is about to report.

**When the calendar is wrong**, scored on the true reaction days:

| Calendar | Bias on the true reaction day | QLIKE, all days (t) | Share of the gain |
| :--- | ---: | ---: | ---: |
| The true release times | 1.00 | -0.222 (-14.8) | 100% |
| One release in five a day early or late | 1.49 | -0.201 (-14.7) | 91% |
| Dates without the time of day (41% of the reactions a day early) | 1.29 | -0.208 (-14.7) | 94% |
| Only the releases with no other release of the company within 45 days (86% of them) | 1.47 | -0.207 (-14.5) | 93% |
| Random dates, four a year for every stock | 3.97 | +0.002 (4.8) | none |
| No calendar | 3.96 | | |

The model spreads the multiple over the neighbouring bars by itself: with every fifth date a day off its multipliers for the day before, the day and the day after are 2.8, 17.3 and 4.1 instead of 1.2, 21.2 and 2.5, and without the time of day the day and the day after share it (12.3 and 10.8). A calendar of random dates gets multipliers between 0.94 and 1.06 and costs a hundredth of what the true one gains.

**The settings.** A window that ends two bars after the event bar leaves bars three to five under-predicted (bias 1.14 and 1.10) and forecasts slightly worse than the default (QLIKE +0.001, t 2.3); one that ends ten bars after forecasts no better (-0.000, t -0.8), and without the bar before, that bar reads 1.14. A half-life of 126 bars is a little better on the reaction day of this panel (-0.013, t -4.2) and 504 or 1,008 a little worse (+0.007 and +0.009, t 2.8 and 2.4); none of them moves the QLIKE of all days in the third decimal, so one year stands. On the reaction day an `event_shrinkage` of 4 forecasts like 8 (t -1.8) and 16 worse (+0.012, t 5.3). The market beta does not rise measurably on the reaction day here: the slope of specific returns on the market factor's return is 0.013 (t 0.5), so the model has no beta of its own for event bars (**Patton & Verardo 2012** find that betas rise on announcement days and revert within two to five days).

**In small universes.** A daily portfolio of 20 to 50 stocks gives the common multipliers a few dozen events a year to rest on. Thirty random universes of 20 stocks that were index members throughout, each with a model of its own (the market and five styles), scored from 2016: the QLIKE per stock-day falls by 0.152 (t -14.6). The reaction day's bias statistic goes from 3.42 to 1.05 and the two days after it from 1.18 to 1.04; a multiplier estimated from so few events is noisy, and a noisy forecast reads above 1 even when it is right on average. Days three to five read 1.04, against 1.11 with a window that ends at two. Windows from `(0, 1)` to `(1, 10)` are within 0.001 of each other in QLIKE. The common multiplier alone leaves the reaction day at 1.18, so the asset's own history counts for more here than in the whole index, and a calendar without the time of day keeps 91% of the gain.

**Longer horizons.** With `horizon=5` the forecast is the mean variance of the next five bars: its QLIKE falls by 0.165 (t -12.6), and the stock-weeks that hold a reaction day (8% of them) go from a bias statistic of 2.05 to 0.99. With `horizon=21` the QLIKE falls by 0.074 (t -4.8) and the stock-months that hold a reaction day (35%) go from 1.34 to 1.02. The months without one read 1.07 with the calendar and 0.95 without it, each off by about as much, with an unchanged QLIKE (+0.004, t 0.2). The column knows one event ahead, so a horizon should not be longer than the gap between two events: with quarterly events in a simulated market the forecast is right up to 63 bars, and at 126 and 252 bars the realised variance is 9% to 21% above it. The model warns.

**Limits.**

- The date has to be known the day before. That holds for earnings releases, and the test takes the releases that took place as scheduled. A profit warning or any other surprise must not be in the column: the day before, nobody could have marked it. Item 2.02 of an 8-K also covers preliminary results, and a release within 45 days of another one of the same company moves the price less (bias 3.06 without the calendar against 4.06, and 0.85 with it): pass the regular quarterly releases where a source tells them apart.
- The figures of this section were measured before a last correction, after which an event bar counts as part of a stock's history. Before it, a stock that had reported looked younger than the panel, and most multipliers learned nothing more until bar 252. The bias statistics by place of the bar were measured again with the correction: each is within 0.001 of the table, the mean multipliers are within 0.05, and the QLIKE is a little lower (t -3.0).
- A stock that does not trade on its reaction day has the reaction in its next return. With `max_stale_bars` the event moves there; without it the model does not use that return.
- The reaction day stays a fat-tailed day: one return in a hundred is beyond three predicted standard deviations.
- The regression of the day still weighs a reporting stock like any other, so part of its return goes into the factor returns of that day and into the residuals of the other stocks. In the simulated markets that is one to two percent of an ordinary bar's variance. A regression that weighs a stock by the variance forecast for its day is a step of its own.
- Only specific variances change. Betas and the factor covariance are those of the model without the calendar, also on the days when a large part of an industry reports.
- The evidence is for US large caps and their earnings releases. Other markets need a calendar source of their own (the SEC's index covers companies that file in the US), and the window, the half-life and the shrinkage were chosen on this panel.

#### Style Characteristics (`style_characteristics`, `exposure_diagnostics`)

`factorlab.risk.characteristics.style_characteristics(panel)` computes the raw characteristics a fundamental risk model is given, from a `(date, ticker)` panel of the free data layer. Each value uses data up to its own date only; `FactorRiskModel` standardizes and lags them. The first thirteen styles are the twelve of the Barra US equity model (**Menchero, Orr & Wang 2011**) plus short-term reversal, as far as free data go: there is no analyst forecast. Long-term reversal and profitability are carried by later commercial models, and so are the last three, read from the cash-flow statement, from five years of accounts and from the growth of the balance sheet and of the share count (the "earnings quality", "earnings variability" and "investment quality" of the Barra models after USE4). Each definition was chosen on the S&P 500 panel of section 7.5.

| Style | Definition | Panel columns |
| :--- | :--- | :--- |
| `size` | log of the market capitalization | `mkt_cap` |
| `beta` | slope of the daily return on the cap-weighted return of the universe, 252 bars | `close` |
| `residual_volatility` | standard deviation of the residuals of that regression | `close` |
| `momentum` | log return from 252 to 21 bars ago | `close` |
| `reversal` | log return over the last 21 bars | `close` |
| `liquidity` | log of the annualized turnover over 63 bars | `dollar_volume`, `mkt_cap` |
| `book_to_price` | book equity over the capitalization | `book_equity`, `mkt_cap` |
| `earnings_yield` | trailing net income over the capitalization | `net_income`, `mkt_cap` |
| `nonlinear_size` | cube of the standardized size, less what a regression on size explains: mid caps against the largest and the smallest names | `mkt_cap` |
| `nonlinear_beta` | the same construction on beta | `close` |
| `leverage` | liabilities over liabilities plus capitalization, and liabilities over total assets, each standardized, then averaged | `total_assets`, `book_equity`, `mkt_cap` |
| `growth` | trend of trailing sales and of trailing net income over five annual points, each over its mean absolute level, standardized, then averaged | `revenue`, `net_income` (one is enough) |
| `dividend_yield` | cash dividends per share of the last 252 bars over the price | `dividends`, `close_unadj`, `split_factor` |
| `long_term_reversal` | log return from 1,260 to 252 bars ago: five years without the last one | `close` |
| `profitability` | trailing net income over total assets, and trailing sales over total assets, each standardized, then averaged | `total_assets`, `net_income`, `revenue` (one of the two is enough) |
| `earnings_quality` | the part of trailing earnings that came in as cash: operating cash flow less net income, over total assets (the accruals of **Sloan 1996** with the sign turned) | `operating_cash_flow`, `net_income`, `total_assets` |
| `earnings_variability` | standard deviation of trailing sales, of trailing net income and of the trailing operating cash flow over five annual points, each over its mean absolute level, standardized, then averaged | `revenue`, `net_income`, `operating_cash_flow` (one is enough) |
| `investment_quality` | minus the log growth of total assets over a year (**Cooper, Gulen & Schill 2008**) and minus the log growth of the share count (**Pontiff & Woodgate 2008**), each standardized, then averaged: a company that expands its balance sheet or issues shares scores low | `total_assets`; `mkt_cap`, `close_unadj`, `split_factor` for the share count |

Without `styles`, every style whose columns the panel has is returned (`CORE_STYLES` names the first eight, the set before the ten later ones). `descriptors=True` adds the raw descriptors of the five composites (`market_leverage`, `book_leverage`, `sales_growth`, `earnings_growth`, `return_on_assets`, `asset_turnover`, `variability_of_sales`, `variability_of_earnings`, `variability_of_cash_flow`, `asset_growth`, `net_issuance`) and `descriptor_weights` changes their weights; a stock that lacks one descriptor gets the others. The share count is the capitalization over the price on today's split basis, so a split is not read as an issue. A style needs history before it has a value (with the default `min_coverage` of one half): about half a year of prices for beta and momentum, two years of accounts for growth, three years of prices for long-term reversal. Until then the model gives the stock the neutral exposure, and it phases a factor in when its first values arrive.

```python
from factorlab.risk import FactorRiskModel
from factorlab.risk.characteristics import CORE_STYLES, style_characteristics

styles = style_characteristics(panel, universe_col="in_universe")           # up to 18 columns
panel = panel.join(styles)
model = FactorRiskModel(style_factors=list(styles.columns), industry_col="industry",
                        weight_col="mkt_cap", universe_col="in_universe").fit(panel)

style_characteristics(panel, styles=CORE_STYLES)                             # the first eight only
style_characteristics(panel, styles=["growth"], descriptors=True,            # sales growth alone, with its inputs
                      descriptor_weights={"growth": {"sales_growth": 1.0, "earnings_growth": 0.0}})
```

Three definitions depart from the commercial ones on purpose, each for a measured reason (S&P 500, 2016 to December 2026, share of days on which the factor's t-statistic exceeds 2 in absolute value):

- **Leverage on liabilities, not on debt.** Long-term debt is missing from the free filings data for one company in eight, and a leverage factor built on it was significant on 17% of the days. Liabilities (total assets less book equity) over liabilities plus capitalization, and over total assets, gave 32% with 12 sectors and 25% with finer industries.
- **Growth of totals, divided by the mean absolute level.** Dividing a trend by the plain mean turns the sign of the growth of a company whose earnings average out negative. Figures per share explained slightly less than totals (30% against 32%) and need a share count restated for splits.
- **A dividend yield from the payments.** The dividends per share on their ex-dates are summed over a year, averaged over 21 bars so that a payment a few days early or late neither counts twice nor drops out (stability 0.990 against 0.986 without), and divided by the price on the same split basis. The cash-flow statement's dividends over the capitalization covered 81% of the stocks instead of 99.5%.

`standardize_exposures` and `orthogonalize_exposures` are the two cross-sectional steps those styles are built with, for assembling a style of your own: the first winsorizes and standardizes exactly as the model does (cap-weighted mean, equal-weighted standard deviation over the estimation universe), the second returns the part of a characteristic that others do not explain.

```python
import numpy as np
from factorlab.risk.characteristics import orthogonalize_exposures, standardize_exposures

# a composite of two descriptors of your own, each standardized first
z = standardize_exposures(panel[["accruals", "asset_growth"]], universe=panel["in_universe"], cap=panel["mkt_cap"])
panel["investment_quality"] = z.mean(axis=1)

# residual volatility with beta taken out, as the Barra model does
panel["residual_volatility_x"] = orthogonalize_exposures(panel["residual_volatility"], panel["beta"],
                                                         universe=panel["in_universe"], weights=np.sqrt(panel["mkt_cap"]))
```

`FactorRiskModel.exposure_diagnostics()` runs the two checks the USE4 notes ask of a factor structure, on every 21st date with the weights of the regression. The **stability coefficient** is the cross-sectional correlation between a style's exposures on a date and a month later: above 0.90 is desirable, below 0.80 the style moves too fast to be held. The **variance inflation factor** is `1 / (1 - R2)` of the regression of a style's exposures on all the other factors: a large value (5 is a common limit) means the others nearly replicate it, and its factor return is noisy. `coverage` is the share of the estimation universe that has a value; the rest gets the neutral exposure 0.

```python
diag = model.exposure_diagnostics(start="2016-01-04")       # one row per style
diag[["coverage", "stability", "stability_min", "vif", "vif_max"]]
diag.attrs["stability"]                                      # dates x styles
```

What the seven styles added after the core eight change on real prices (the three read from the accounts in December 2026 are measured in the next section): the S&P 500 panel of section 7.5, one-day forecasts on 2,752 days from 2016 to December 2026, each model with three years of history at the start. A "tilt" is the fifth of the index with the highest value of a characteristic, equally weighted, less the fifth with the lowest, rebalanced monthly: the bet a portfolio with a style exposure makes. A bias statistic of 1.00 is calibrated, above 1 the risk was under-predicted. The first four columns come from the model with 12 sectors and all fifteen styles.

| Style | Days with \|t\| above 2 | Factor volatility | Stability, mean (lowest month) | VIF, mean (highest) | Tilt bias, 12 sectors: 8 styles | 15 styles | 49 industries folded: 8 styles | 15 styles |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `size` | 45% | 3.1% | 1.00 (0.99) | 2.2 (3.9) | 1.12 | 1.04 | 1.13 | 1.04 |
| `beta` | 62% | 7.7% | 0.99 (0.65) | 3.1 (5.6) | 1.08 | 1.07 | 1.07 | 1.07 |
| `residual_volatility` | 31% | 3.8% | 0.99 (0.79) | 3.3 (5.0) | 1.07 | 1.05 | 1.07 | 1.05 |
| `momentum` | 57% | 5.5% | 0.91 (0.61) | 2.0 (3.6) | 1.11 | 1.11 | 1.13 | 1.12 |
| `reversal` | 44% | 5.4% | -0.02 (-0.49) | 1.6 (3.3) | 1.27 | 1.24 | 1.26 | 1.23 |
| `liquidity` | 28% | 3.4% | 0.97 (0.92) | 3.7 (5.7) | 1.07 | 1.05 | 1.07 | 1.05 |
| `book_to_price` | 25% | 2.9% | 0.99 (0.97) | 2.5 (3.3) | 1.09 | 1.07 | 1.10 | 1.08 |
| `earnings_yield` | 22% | 2.6% | 0.95 (0.63) | 2.0 (2.9) | 1.15 | 1.14 | 1.13 | 1.14 |
| `nonlinear_size` | 15% | 1.9% | 0.99 (0.94) | 1.1 (1.3) | **1.25** | **1.05** | **1.27** | **1.05** |
| `nonlinear_beta` | 25% | 2.0% | 0.95 (0.27) | 1.3 (1.8) | **1.15** | **1.07** | **1.14** | **1.06** |
| `leverage` | 32% | 2.8% | 1.00 (0.99) | 2.1 (2.4) | **1.54** | **1.05** | **1.40** | **1.08** |
| `growth` | 24% | 2.5% | 0.98 (0.90) | 2.2 (2.7) | **1.47** | **1.04** | **1.42** | **1.05** |
| `dividend_yield` | 28% | 2.5% | 0.99 (0.95) | 1.8 (2.2) | **1.26** | **1.05** | **1.23** | **1.06** |
| `long_term_reversal` | 32% | 3.2% | 0.98 (0.92) | 2.3 (4.4) | **1.54** | **1.07** | **1.49** | **1.08** |
| `profitability` | 23% | 2.7% | 0.99 (0.93) | 2.9 (3.6) | **1.25** | **1.04** | **1.21** | **1.05** |

| Model | Factors | Tilts with a bias between 0.8 and 1.2 | Random long-short bias | Min-variance bias | QLIKE | Realised volatility | Least risky eigenfactors, bias |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 sectors, 8 styles | 21 | 8 of 15 | 1.05 | 0.97 | 1.55 | 12.20% | 1.09 |
| 12 sectors, 15 styles | 28 | 14 of 15 | 1.05 | 0.98 | 1.53 | 12.08% | 1.11 |
| 49 industries folded at 10, 8 styles | 33 | 8 of 15 | 1.05 | 1.00 | 1.47 | 11.99% | 1.11 |
| 49 industries folded at 10, 15 styles | 40 | 14 of 15 | 1.05 | 1.00 | 1.46 | 11.77% | 1.12 |

- **A missing style is a missing risk.** With the eight core styles the risk of a tilt on leverage or on the long-term return was under-predicted by 54% with 12 sectors (40% and 49% with finer industries), on growth by 47%, on dividend yield, profitability and mid caps against both ends (`nonlinear_size`) by a quarter, on `nonlinear_beta` by 15%. With all fifteen the seven tilts come out at 1.04 to 1.08, like the tilts on seven of the first eight styles (1.04 to 1.14; reversal is the exception, below). Added one at a time to the finer industries, each factor repairs its own tilt (to between 1.05 and 1.10) and only part of the others: leverage alone leaves growth at 1.34 and the long-term return at 1.44; the long-term return alone, the one with the widest reach, leaves leverage at 1.33 and growth at 1.21.
- **Nothing else moves, and the optimized portfolio gains a little.** Random and index portfolios keep their bias within 0.003, and with the finer industries so do industry bets inside sectors. The minimum-variance portfolio is less risky with fifteen styles (12.08% against 12.20% with 12 sectors, 11.77% against 11.99% with finer industries) and its QLIKE slightly better (1.53 against 1.55, 1.46 against 1.47); its bias moves from 0.97 to 0.98 and stays at 1.00. The least risky eigenfactor portfolios are under-predicted by one to two points more (1.11 against 1.09, 1.12 against 1.11).
- **Every factor is there on real days.** A factor without effect is significant on about 5% of the days. The weakest here, `nonlinear_size`, is on 15%; leverage and the long-term return on 32%, more than book-to-price. The new styles take from the old ones they overlap with: next to them book-to-price is significant on 25% of the days instead of 34% and earnings yield on 22% instead of 30%, and with finer industries leverage and dividend yield fall to 24% and 21%, because industries carry part of both.
- **Stability.** Fourteen styles have a mean stability coefficient above 0.90, and the five new ones built on accounts, dividends or five years of prices never fell below it. `momentum` (0.91) was below 0.80 in 6 of 131 months, the lowest in March 2021, when the crash of March 2020 left its window. `nonlinear_beta` (0.95) was below 0.80 in 3 months and `earnings_yield` in 2; `beta` fell to 0.65 and `nonlinear_beta` to 0.27 in the month from 5 March 2020, when the crash rewrote the betas. `reversal` fails the rule by construction (-0.02): a one-month return shares nothing with the next one. Its factor is real (significant on 44% of the days), but the exposure cannot be held for a month, and its tilt is the one the model under-predicts (1.23 to 1.27 with or without the new styles). The cause has not been isolated; the specific risk of stocks that have just moved a lot is the first suspect.
- **Collinearity.** No style has a mean VIF above 4. The three highest are `liquidity` (3.7), `residual_volatility` (3.3) and `beta` (3.1), which describe the same volatile, heavily traded stocks; liquidity exceeded 5 in 5 of 132 months, beta in 2 and residual volatility in 1. Of the new styles `profitability` is the highest (2.9; it shares its numerator with earnings yield), the others stay at or below 2.3 with 12 sectors.

These figures come from one index of large companies and one eleven-year period, and each definition was chosen on that same panel: the comparison with and without a factor is out of sample in time, the choice between definitions is not. The filings data cover 97.6% of the stocks for growth and 99% for leverage and profitability, so on a universe with thinner fundamentals check `coverage` first.

#### Factors a Model Lacks: the Tilt Test, Account Styles, Macro Sensitivities & the Placebo (`tilt_portfolios`, `macro_sensitivities`, `macro_shocks`)

**The test.** A characteristic belongs in a risk model when stocks that share it move together more than the model knows. Random portfolios average over every direction and hide that; the portfolio long the fifth of the stocks with the highest values and short the lowest fifth is exposed to nothing else as much. `tilt_portfolios(characteristic)` builds it, rebuilt every `step` bars, and the scorecard holds each row until the next. Scored under the model without the characteristic and under the model with it, on the same days (`compare_risk_models(baseline=...)`), it answers two questions: is risk missed, and does the factor bring it back.

```python
from factorlab.risk import FactorRiskModel, compare_risk_models, tilt_portfolios

tilt = tilt_portfolios(panel["earnings_quality"], universe=eligible, start="2015-12-31")     # weights, monthly
models = {"before": FactorRiskModel(style_factors=styles, **settings).fit(panel),
          "with":   FactorRiskModel(style_factors=styles + ["earnings_quality"], **settings).fit(panel)}
card = compare_risk_models(models, returns, baseline="before", start="2015-12-31", universe=eligible, caps=caps,
                           portfolios={"tilt": tilt}, by_date=True)
card.loc[(slice(None), "tilt"), ["bias", "qlike_diff", "qlike_t"]]     # 1.12 before, 1.04 with, t -2.3
```

**Macro sensitivities.** `macro_sensitivities(panel, shocks)` adds a different kind of style: for each series, the slope of a stock's return on the shock of the series over the last 252 bars, with the market's return held in the regression, so that the characteristic is what the stock does on a day rates rise that the market does not do. Returns and shocks are summed over five bars first, because the series of different markets are not read at the same hour (the dollar index is a noon rate, Treasury yields a mid-afternoon one). `macro_shocks(levels, calendar)` turns levels into shocks on the dates of the panel: a yield's change, a price's log return, a series quoted on another calendar carried for five bars at most, and no shock after the last quote of a series (the oil price comes a week late). `FredClient().macro_levels()` reads the three series used below (ten-year Treasury yield, West Texas Intermediate, the broad dollar index) and `EcbClient().macro_levels()` the euro area's (ten-year AAA yield, dollars per euro); section 5.13 has the key FRED's API takes.

```python
from factorlab.data.sources import FredClient
from factorlab.risk.characteristics import macro_sensitivities, macro_shocks

dates = panel.index.get_level_values(0).unique()
shocks = macro_shocks(FredClient().macro_levels(start=dates[0]), dates)                 # rate, oil, dollar
panel = panel.join(macro_sensitivities(panel, shocks, universe_col="in_universe"))    # rate_sensitivity, ...
model = FactorRiskModel(style_factors=styles + ["rate_sensitivity", "oil_sensitivity", "dollar_sensitivity"],
                        **settings).fit(panel)
```

**For one list.** `macro_reading` asks the same question of a list instead of every stock: what today's weights did in the past year when the yield, oil or the dollar moved, beyond the market, as the return on a month's usual move of each series with a margin of error. Its margins hold on series that have nothing to do with the returns (4.4% of such readings were more than 1.96 margins from zero; the Hansen-Hodrick and Newey-West errors gave 8.9%), and it says what such a reading has been worth: of 16,008 readings of lists of ten S&P 500 shares from 2016 to 2026 a bit more than half came back in the following six months, and the direction held in 57% of the weakest and 92% of the clearest. The account page of the daily script shows it under the holdings. Guide: [docs/macro_reading.md](docs/macro_reading.md).

```python
from factorlab.risk import backcast_returns, macro_reading

reading = macro_reading(backcast_returns(weights, returns), shocks, market=index_returns)
reading.table[["typical_move", "effect", "effect_error", "expected", "direction_held"]]
```

**The placebo.** A sensitivity is estimated from past returns, and any sort on past co-movement gathers stocks that move together for a reason the model lacks. Sensitivities to series of random numbers, built the same way, show it: on the S&P 500 their tilts carry a quarter to a third more risk than the model predicts (bias 1.25 to 1.32 over the series tried, random numbers and macro series shifted in time), and as styles they are significant on 21% to 26% of the days, where a factor without effect should be on 5%. The fifteen-style model leaves common structure in its residuals, and whatever is estimated from returns finds some of it. So a sensitivity has to be judged against the placebo, not against zero: pass random numbers as `shocks`. On a simulated market that the model describes fully the placebo tilt reads 0.94 to 1.12 over 20 seeds; with one macro series moving the stocks it reads 1.05 to 1.36, the tilt on the true sensitivity 2.3 to 2.6, and both come back to 0.92 to 1.05 once the true sensitivity is a style (`tests/test_macro_sensitivities.py`; `simulate_factor_panel(n_macro=...)` simulates such series).

**On real prices.** The S&P 500 panel of section 7.5, one-day forecasts on 2,752 days from 2016 to December 2026, the library's defaults (the market factor's GARCH forecast among them, which is why the minimum-variance figures differ from the table above, measured before that default). The model before has the fifteen styles of the previous section. "With it" is the model that adds the candidate's group: the three account styles, the three sensitivities, or the three placebo sensitivities. The t-statistic compares the QLIKE of the tilt under the two models day by day (negative: better with it). Section 7 of `examples/factor_risk_model_real_prices.py` (`--new-factors`) prints these tables.

| Candidate | Tilt bias, 12 sectors: before | with it (t) | 49 industries folded: before | with it (t) | Days with \|t\| above 2 (first half, second half) | Factor volatility | Stability | VIF | Coverage |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `earnings_quality` | 1.12 | 1.04 (-2.3) | 1.10 | 1.04 (-2.0) | 20% (14%, 26%) | 2.0% | 0.95 | 1.7 | 98.9% |
| `earnings_variability` | 1.12 | 1.06 (-3.5) | 1.12 | 1.06 (-3.1) | 17% (14%, 21%) | 2.3% | 0.99 | 2.4 | 97.6% |
| `investment_quality` | 1.25 | 1.14 (-6.6) | 1.26 | 1.16 (-6.6) | 14% (13%, 16%) | 1.6% | 0.95 | 1.5 | 99.3% |
| `rate_sensitivity` | 1.37 | 1.04 (-6.7) | 1.33 | 1.04 (-5.8) | 35% (35%, 34%) | 4.2% | 0.96 | 4.0 | 99.7% |
| `oil_sensitivity` | 1.36 | 1.03 (-4.6) | 1.33 | 1.02 (-4.6) | 28% (24%, 32%) | 3.6% | 0.95 | 3.1 | 99.7% |
| `dollar_sensitivity` | 1.35 | 1.05 (-6.8) | 1.30 | 1.04 (-6.1) | 28% (26%, 30%) | 3.2% | 0.94 | 2.7 | 99.7% |
| placebo, three series | 1.29 to 1.32 | 1.11 to 1.13 (-5.5 to -6.6) | 1.25 to 1.28 | 1.11 to 1.13 (-5.5 to -6.0) | 23% to 26% | 2.1% to 2.3% | 0.91 | 1.5 to 1.6 | 99.7% |

| Model, 12 sectors | Style factors | Random long-short bias (QLIKE t) | Optimized on random alphas | Least risky eigenfactors | Min-variance bias | Realised volatility | Its variance against the model before (t) | Mahalanobis |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| before | 15 | 1.06 | 1.02 | 1.11 | 1.01 | 11.83% | | 1.086 |
| + account styles | 18 | 1.06 (-1.8) | 1.02 | 1.11 | 1.01 | 11.83% | -0.0% (-0.1) | 1.082 |
| + macro sensitivities | 18 | 1.06 (-6.1) | 1.02 | 1.13 | 1.02 | 11.47% | -6.0% (-2.1) | 1.083 |
| + both | 21 | 1.05 (-6.5) | 1.02 | 1.12 | 1.01 | 11.49% | -5.7% (-2.1) | 1.080 |
| + placebo, 11 draws of three series | 18 | 1.06 (-0.4 to +2.7) | 1.02 | 1.11 to 1.12 | 1.01 to 1.02 | 11.59% to 11.87% | -4.1% to +0.6%, mean -1.9% (-1.5 to +0.2) | 1.083 to 1.084 |
| **49 industries folded at 10** | | | | | | | | |
| before | 15 | 1.06 | 1.01 | 1.12 | 1.03 | 11.56% | | 1.079 |
| + account styles | 18 | 1.06 (-0.8) | 1.01 | 1.12 | 1.03 | 11.55% | -0.1% (-0.1) | 1.075 |
| + macro sensitivities | 18 | 1.05 (-5.6) | 1.01 | 1.13 | 1.04 | 11.34% | -3.8% (-1.6) | 1.076 |
| + both | 21 | 1.05 (-5.7) | 1.01 | 1.13 | 1.03 | 11.34% | -3.7% (-1.8) | 1.072 |
| + placebo, one draw | 18 | 1.06 (+0.5) | 1.01 | 1.12 | 1.04 | 11.43% | -2.1% (-1.3) | 1.076 |

- **The account styles repair their own tilts and change nothing else.** The risk of a portfolio sorted on asset growth and share issuance was under-predicted by 25%, on accruals and on the variability of earnings by 12%; with the three styles the figures are 14%, 4% and 6%, each a significant gain. They are weaker factors than the earlier ones (significant on 14% to 20% of the days, the earlier styles on 15% to 62%), more present since mid-2021 than before, and neither random nor optimized nor minimum-variance portfolios move. They take from `growth`, which they overlap with (significant on 24% of the days before, 18% with them). They are in the default set of `style_characteristics`; the end-to-end example puts them last in its order of priority, so a small universe does not get them.
- **Rates, oil and the dollar carry risk the model lacked, beyond what the placebo shows.** Their tilts were under-predicted by 35% to 37% and come back to within 5%. Three things separate them from the placebo. As styles they take part of the placebo tilts' excess (1.29 to 1.32 becomes 1.18 to 1.22, t -5.4 to -6.8), and the placebo styles take nothing of theirs (1.34 to 1.39). They improve the forecasts of 100 random long-short portfolios (t -6.1 with 12 sectors, -5.6 with finer industries), which no placebo does (t -0.4 to +2.7 over the 11 draws of the run, and a placebo model forecasts the tilts on the account styles slightly worse, t +1.8 to +3.5). And their factor returns are larger (3.2% to 4.2% a year against 2.1% to 2.3%) and significant more often (28% to 35% of the days against 23% to 26%), in both halves of the test. They overlap with what was there: next to them `beta` is significant on 56% of the days instead of 62%, `leverage` on 27% instead of 32% and `book_to_price` on 21% instead of 25%, and the rate sensitivity has the highest variance inflation factor of the model (4.0).
- **The minimum-variance portfolio gains more than with any placebo, by a margin eleven years do not settle.** With the sensitivities it realised 6.0% less variance with 12 sectors (t -2.1; 9.2% less to mid-2021, 1.5% less since) and 3.8% less with finer industries (t -1.6). Placebo sensitivities gain too, because estimated exposures of any kind absorb a little of the hidden structure: over the 11 draws of the run a placebo trio changes that variance by -4.1% to +0.6% (mean -1.9%), and over ten more draws with other random numbers by -4.5% to +2.0%. None of the 21 reaches the 6.0% of the macro series, which would happen one time in 22 if the macro series were a placebo themselves; four come within two points of it, and with finer industries the one placebo draw scored there gave -2.1% against -3.8%. Portfolios optimized on random alphas keep their bias, and the least risky eigenfactors are under-predicted by two points more (1.13 against 1.11; 1.11 to 1.12 with a placebo), as with every factor added so far.
- **Why three series, a year and a week.** The breakeven inflation rate, the slope of the yield curve and the real yield were each significant as often as the three kept (34% to 37% of the days) but say what the ten-year yield says: with inflation the variance inflation factor of the rate sensitivity goes from 4.0 to 6.1 and the minimum-variance portfolio does not move (11.49%); next to the slope of the yield curve it reaches 22. The credit spread (Baa less ten-year, 27% of the days, tilt 1.32) and the VIX (29%, 1.28) are at the level of the placebo. Estimated on daily returns the three give 11.55% for the minimum-variance portfolio instead of 11.47%, on windows of 126 or 504 bars 11.51%, on monthly returns 11.68%: no setting is clearly better than a year of weekly returns, which was the choice made before looking.
- **What was tested and left out.** Balance-sheet accruals (the filings give them for 85% of the stocks, and a composite with the cash-flow measure was significant on 16% to 17% of the days against 20% for the cash-flow measure alone); five-year trends of assets, issuance and capital expenditure in place of the one-year changes (the tilt on the one-year measures is the one the model missed, 1.25 against 1.15, and capital expenditure is filed by five companies in six); return seasonality (**Heston & Sadka 2008**: significant on 24% of the days, but the exposure of one month says nothing about the next, stability -0.02); skewness (its tilt was already predicted, 1.08) and the highest daily return of the month (**Bali, Cakici & Whitelaw 2011**: stability 0.49, VIF 4.1); downside beta (**Ang, Chen & Xing 2006**) and coskewness (**Harvey & Siddique 2000**), both at the level of the placebo (tilts 1.27 and 1.25, significant on 26% and 22% of the days).
- **Statistical factors are the general remedy, and here the weaker one.** The placebo says the residuals hold common structure. Principal components of the standardized specific returns (252 days, half-life 126, eigenvalues shrunk by the spiked-model formula, the approach of **Hentschel 2025**) confirm it, the largest eigenvalue being 24 against a noise edge of 7. Ten such factors added to the covariance moved the placebo tilt from 1.28 to 1.22 only, left the minimum-variance portfolio where it was (11.83%) and worsened the portfolios optimized on random alphas (bias 1.015 to 1.034; 1.095 without shrinkage). They are not in the library; factors fitted by expectation-maximization, as **Tzikas et al. 2026** add them to a commercial model, are the lead. The next section has the test of whether anything is left.

- **Crowding among hedge-fund-like managers is an option (`fund_crowding`).** The log of the days of trading that their holdings amount to, from Form 13F (**Brown, Howard & Lundblad 2022**). The risk of its tilt was under-predicted by 24% and by 8% with the style (t -5.7), which is significant on 16% of the days; the best of 20 copies shuffled within industry and size reaches 8% of the days and a sixth of the gain. The same exposure from all other managers' holdings gains nothing. Random and minimum-variance portfolios don't move. Short interest and word counts of annual reports (artificial intelligence, China) didn't beat their placebos: `docs/ownership_factors.md`, section 5.

The tables were made before the market values were corrected; repeated on the corrected panel with 12 sectors and one placebo draw, no tilt bias moves by more than 0.01 (section 7.5). These figures have the limits of the previous section: one index of large companies, one period, and candidates chosen on the panel that scores them. The placebo is the control for the sensitivities. The account styles were not picked here (commercial models carry all three), but their definitions were: the cash-flow measure of accruals over a composite, one-year changes over five-year trends. There is no real-price evidence for Europe yet, and the sensitivities are not wired into the daily examples: they need a macro series fetched every day, and a stock needs half a year of returns before it has one.


#### What the Residuals Still Share: the Mosaic Permutation Test (`mosaic_residuals`, `mosaic_permutation_test`)

**The question.** A factor model claims that what its factors leave of a return is specific to the stock. The placebo of the previous section says the claim fails, without saying by how much or whether a new factor repairs it. The usual checks have nothing to be read against: the residuals of one cross-sectional regression are correlated by construction, and returns have fat tails and volatilities that drift. **Spector, Barber, Hastie, Kahn & Candès (2024)** give a test that is exact in finite samples. The panel is cut into tiles, a batch of consecutive dates by a random group of stocks, and the residuals of each tile come from a regression on its own stocks alone. If the specific returns are independent across stocks, the tiles of a batch are independent, and the dates of each tile can be shuffled separately without changing the distribution of the whole. Whatever statistic is computed on the residuals, its rank among its values on shuffled copies is a valid p-value.

```python
from factorlab.risk import mosaic_permutation_test, mosaic_residuals

residuals = mosaic_residuals(returns, model, batch=2, universe=eligible, start="2016-01-04")    # a fitted FactorRiskModel
mosaic_permutation_test(residuals, "top_eigenvalue", n_permutations=200)    # statistic, null_mean, excess, p_value
mosaic_permutation_test(residuals, "top_eigenvalue", window=252)            # the same, year by year
```

`mosaic_residuals` takes a fitted `FactorRiskModel`, one table of exposures, a mapping of dates to tables or a function of the date, with regression weights and a universe if wanted, and never regularizes (a ridge penalty would leave a trace of the factors in the residuals of every tile). The statistics are the paper's mean of each stock's largest absolute correlation (`"mean_max_corr"`) and a quantile of those (`"max_corr_quantile"`, for a few stocks that move together), the share of the residual variance on the first principal component (`"top_eigenvalue"`, which is what a missing style moves: on a simulated market a fitted model one style short is refused by it with p = 0.005 on each of six seeds and by the correlations on two), or a function of the correlation matrix. `excess` is the statistic over its mean on the copies, less one. The frame may be cut before the test, to one sector (`residuals[names]`) or a stretch of dates: the tiles are found by label. A stock that is alone in its industry is fitted exactly, leaves no residual and takes no part. The statistic has to be chosen before looking: the p-value of the best of several is not a p-value.

**Exposures that move every day.** The test needs exposures that are fixed inside a tile and owe nothing to its returns, and the paper's application has them (a commercial model that publishes exposures once a week). A model with daily exposures is tested here as the model that reads them at the close before a batch and holds them through it, and the length of the batch then matters. On a simulated model that is right, with exposures that drift a little every day and one style built from the returns of the last month, tiles of ten days refuse the model 19 to 27 times in 40 at the 5% level: what the exposures move by in ten days is read as a missing factor. Tiles of two days refuse it 1 to 3 times in 40, where 2 are expected, so `batch=2` is the setting for a daily model. The paper's own remedy for exposures that change at every observation (the exposures of two neighbouring days side by side, its section 5.3) is not offered: it needs exposures given from outside, and the styles of an equity model follow the price. With one exposure that moves with the day's return, the regression takes the first day's specific returns out of the first day's residuals, and that variant refused a model that is right 25 times in 30. Short tiles have a price. A shuffled copy of a tile of two days is the tile itself half of the time, so the copies keep half of what the tiles share, and the excess reads about half of the distance to independent residuals. The p-value is exact for every length.

**On real prices.** The S&P 500 panel and the models of the previous section, 2,752 days from 2016 to December 2026, tiles of two days, 200 copies (0.005 is the lowest p-value they can give); by year on ten windows of 252 days that do not overlap. The stocks are split into three groups with 12 sectors and into two with finer industries (five stocks per factor of the model before, the paper's rule, and the same split for every model of a block), so the figures compare inside a block of the table and not between the two. Section 7 of `examples/factor_risk_model_real_prices.py` (`--new-factors`) prints this table.

| Model, 12 sectors, three groups of stocks | First component of the residuals | Shuffled copies | Excess (p) | By year: mean excess, windows refused at 5% |
| :--- | ---: | ---: | ---: | ---: |
| before, 15 styles | 1.82% | 1.36% | +33.8% (0.005) | +25.1%, 10 of 10 |
| + account styles | 1.76% | 1.31% | +33.9% (0.005) | +24.5%, 9 of 10 |
| + macro sensitivities | 1.36% | 1.19% | +15.0% (0.005) | +17.5%, 9 of 10 |
| + both | 1.34% | 1.17% | +14.9% (0.005) | +16.8%, 9 of 10 |
| + placebo, 11 draws of three series | 1.54% to 1.66% | 1.21% to 1.27% | +27.6% to +32.8%, mean +30.8% (0.005 each) | +22.6% to +23.9%, 9 or 10 of 10 |
| **49 industries folded at 10, two groups of stocks** | | | | |
| before, 15 styles | 1.62% | 1.41% | +14.9% (0.005) | +17.1%, 10 of 10 |
| + account styles | 1.59% | 1.39% | +14.6% (0.005) | +16.9%, 10 of 10 |
| + macro sensitivities | 1.41% | 1.29% | +9.0% (0.005) | +10.5%, 9 of 10 |
| + both | 1.39% | 1.28% | +8.5% (0.005) | +10.3%, 9 of 10 |
| + placebo, 5 draws of three series | 1.48% to 1.54% | 1.31% to 1.36% | +10.5% to +14.4%, mean +12.6% (0.005 each) | +15.3% to +15.8%, 9 or 10 of 10 |

- **Every model is refused, in nearly every year.** The specific returns of the S&P 500 are not independent under any of the models, with the strongest evidence 200 copies can give. Year by year every model is refused in nine windows of ten (at 0.005 with 12 sectors, at 0.02 or less with finer industries); the exception is the year 2020, where the excess is 6% to 10% and six of the fifteen models with 12 sectors and five of the nine with finer industries pass at the 5% level. The risk model's forecasts were tested portfolio by portfolio before; this is the first test of its central assumption, and it fails it. The paper reports the same kind of finding for the commercial model it tests: most of the large correlations explained, unexplained ones among certain real estate stocks, and a better fit with factors added.
- **The rate, oil and dollar sensitivities take away more than half of what the test sees, and a placebo a tenth.** The excess falls from 33.8% to 15.0%, and the first component from 1.82% of the residual variance to 1.36%. Eleven trios of sensitivities to random numbers, three more regressors each as well, leave 27.6% to 32.8%: the macro series stand about ten times the spread of the placebos below their mean. The gain is in both halves of the sample (below every placebo draw in six of the ten years, among them 2022, 2023 and 2024), where the gain of the minimum-variance portfolio was almost all before mid-2021. With finer industries the excess falls from 14.9% to 9.0%, against 10.5% to 14.4% for five placebo trios: below each of them, by less on the whole sample (two times their spread) and in nine of the ten years one by one. This is the strongest evidence in this file that the three sensitivities are factors and not an artefact of estimating exposures from returns.
- **The account styles change nothing here** (33.9% against 33.8%, and 14.6% against 14.9%). They repair the forecasts of portfolios sorted on them; they are not what the residuals have in common.
- **More is left.** With the sensitivities the model is still refused at 0.005. What remains is the case for statistical factors fitted to the residuals (**Tzikas et al. 2026**), with this test as the measure of what they take away.
- **Tiles of ten days would have hidden the difference.** With them the same models read +62% before, +59% with the sensitivities and +59% to +62% with a placebo: what fifteen styles move by in ten days dominates.

The limits: the test holds exposures for two days, so a style that turns over within days (the 21-day reversal) contributes a little to every model's figure; the eigenvalue statistic was chosen on simulated markets, but a first version of this run, with tiles of ten days, was looked at with the correlation statistic too; and the sample is the one the candidates were chosen on.

---

### 5.8 Portfolio Construction, Sorts, FMP & Optimization Suite

#### Portfolio Construction (`factorlab.portfolio.construction`)

- `PortfolioSort`: Single, double (`2x3` Fama-French), and triple conditional (`as_conditional=True`) or independent (`as_conditional=False`) quantile portfolio sorts with causal lagging (`lags=1`), equal or market-cap weighting, long-short `"HML"` spread construction, and `newey_west_tstat()`.
- `FMP`: Cross-sectional **Factor-Mimicking Portfolios** via Maximum Correlation (`method="mcp"`) or Generalized Least Squares (`method="ml"` / `"gls"`), supporting multi-factor orthogonal unit exposure ($\mathbf{B}^{\top}\mathbf{W} = \mathbf{I}_K$ via `orthogonalize=True`), shrinkage covariance (`risk_estimator="ledoit_wolf"`), and `normalize_weights="dollar_neutral" | "l1" | "long_only"`.
- `Weights` & `EqualWeightedMarketReturn`: Causal lagged market-cap weights and equal-weighted universe benchmark returns.

#### Portfolio Optimization Suite (`factorlab.portfolio.optimization`)

All **16** registered optimizers inherit from `PortfolioOptimizerBase` (supporting `window_size`, `risk_estimator` including `"qis_covariance"` and `"gerber_covariance"`, `vol_target`, `leverage`, and exact Euclidean capped-simplex box-bound projection) and can be instantiated directly or via `PortfolioOptimizer.create_optimizer(method, **kwargs)`:

| Optimizer Class | Factory Key | Formulation & Features |
| :--- | :--- | :--- |
| `EqualWeighted` | `"equal_weighted"` | $1/N$ benchmark (when `signal=1`) or equal-risk-budget signal scaling ($s_i / N$). |
| `InverseVolatility` | `"inverse_volatility"` | Diagonal inverse standard deviation ($w_i \propto 1/\sigma_i$). |
| `InverseVariance` | `"inverse_variance"` | Diagonal inverse variance ($w_i \propto 1/\sigma_i^2$). |
| `SignalWeighted` | `"signal_weighted"` | Cross-sectional conviction-proportional long-short / long-only weights ($w_i = s_i / \sum_j \lvert s_j \rvert$). |
| `MinVolOptimizer` | `"min_vol"` | Global Minimum Variance ($\min_{\mathbf{w}} \mathbf{w}^{\top}\boldsymbol{\Sigma}\mathbf{w}$) with box bounds (`min_weight`, `max_weight`) and dual CVXPY/SLSQP solvers. |
| `RiskParity` | `"risk_parity"` | Exact **Spinu (2013)** strictly convex log-barrier Equal Risk Contribution ($\text{RC}_i = w_i (\boldsymbol{\Sigma}\mathbf{w})_i = \sigma_p^2 / N$) or custom risk budgets. |
| `MaxDiversification` | `"max_diversification"` | **Choueifaty & Coignard (2008)** Maximum Diversification Ratio ($\max_{\mathbf{w}} \frac{\mathbf{w}^{\top}\boldsymbol{\sigma}}{\sqrt{\mathbf{w}^{\top}\boldsymbol{\Sigma}\mathbf{w}}}$) via homogenized convex conic reformulation. |
| `HRP` | `"hrp"` | **López de Prado (2016)** Hierarchical Risk Parity (correlation-distance clustering + quasi-diagonalization + recursive bisection). |
| `HERC` | `"herc"` | **Raffinot (2018)** Hierarchical Equal Risk Contribution supporting silhouette optimal gap clustering and `variance`, `std`, `cvar`, or `cdar` cluster risk measures. |
| `NCO` | `"nco"` | **López de Prado (2019)** Nested Clustered Optimization (`min_var` or `max_sharpe` intra-/inter-cluster optimization with Marchenko-Pastur `denoise=True`). |
| `CVaROptimizer` | `"cvar"` | **Rockafellar & Uryasev (2000)** linear/conic Conditional Value-at-Risk (`objective="min_cvar"` or `"mean_cvar"`, `confidence_level=0.95`, $L_1$ `turnover_penalty`). |
| `CDaROptimizer` | `"cdar"` | **Chekhlov, Uryasev & Zabarankin (2005)** exact convex path-dependent Conditional Drawdown-at-Risk & Max-Drawdown LP (`objective="min_cdar"`, `"mean_cdar"`, or `"min_max_dd"`, `dollar_neutral`, $L_1$ `turnover_penalty`, dual `CLARABEL` + SciPy `HiGHS` solvers). |
| `BlackLittermanOptimizer` | `"black_litterman"` | **Black & Litterman (1992)** / **He & Litterman (1999)** / **Idzorek (2005)** Bayesian factor-views optimizer combining equilibrium prior $\boldsymbol{\Pi} = \delta\boldsymbol{\Sigma}\mathbf{w}_{\text{eq}}$ with `"absolute"` or `"factor_characteristic"` views via singularity-free Woodbury/Kalman posterior $(\boldsymbol{\mu}_{\text{BL}}, \boldsymbol{\Sigma}_{\text{BL}})$. |
| `MeanVarianceOptimizer` | `"mean_variance"` | Institutional MVO ($\max_{\mathbf{w}} \mathbf{w}^{\top}\boldsymbol{\mu} - \frac{\lambda}{2}\mathbf{w}^{\top}\boldsymbol{\Sigma}\mathbf{w} - \tau \lVert \mathbf{w} - \mathbf{w}_{t-1} \rVert_1$) with **Grinold-Kahn** implied return scaling ($\boldsymbol{\mu} = \text{IC} \cdot \boldsymbol{\sigma} \circ \mathbf{s}$), `fully_invested=True`, and `dollar_neutral=True`. |
| `ConstrainedMeanVarianceOptimizer` | `"constrained_mean_variance"` | `MeanVarianceOptimizer` plus `benchmark`, `tracking_error` or `max_volatility` second-order cone, `factor_bounds`, multi-hierarchy `groups` (`{"sector": ..., "country": ...}`) and `group_bounds` (absolute or benchmark-relative), `max_active_weight`, hard `max_turnover`, asymmetric per-asset `buy_cost` (e.g. French/Italian/Spanish FTT) and `sell_cost` amortized over `holding_period`, and `FactorRiskModel` conic risk ($\lVert\mathbf{F}^{1/2}\mathbf{B}^{\top}\mathbf{x}\rVert^2 + \lVert\mathbf{D}^{1/2}\mathbf{x}\rVert^2$). Portfolios with few names (`max_names`, `min_position`, with a bound on how far from the best choice the result can be), `min_effective_holdings`, `names_frontier` for accounts that pay a fee per order, and `attribution()` of the portfolio to forecasts, constraints and costs: section 5.17. |
| `TopPicksOptimizer` | (class only) | A short long-only list whose picks are replaced only when a replacement earns more than it costs (section 5.20). |
| `EnhancedPortfolioOptimizer` | `"epo"` | **Pedersen, Babu & Levine (2021, *FAJ*)** Enhanced Portfolio Optimization: `MeanVarianceOptimizer` with every correlation multiplied by `1 - shrinkage` (0 is plain mean-variance, 1 ignores correlations), optional anchor portfolio (`"equal_weight"`, `"inverse_volatility"`, `"inverse_variance"` or a Series). The default 0.75 is the authors' value: `select_epo_shrinkage(signals, returns)` chooses it at each date from past results only. `epo_covariance` and `epo_weights` give the closed forms (section 5.16). |
| `GarleanuPedersenOptimizer` | `"garleanu_pedersen"` | **Gârleanu & Pedersen (2013, *JF*)** multi-period dynamic optimal trading policy under mean-reverting predictors and transaction costs: solves the exact scalar Riccati partial trade rate $a^* \in (0, 1]$ and attenuates multi-horizon alpha sleeves (`sleeve_decays`) by $m(\phi_k) = (1 + \phi_k \rho \kappa a^* / \gamma)^{-1}$ inside a constrained conic aim portfolio ($\mathbf{w}_t = (1 - a^*)\mathbf{w}_{t-1} + a^*\mathbf{w}_t^{\text{aim}}$). Decays, discount and risk are per bar: a portfolio that trades only every few bars needs `bars_per_step` (21 for a monthly rebalance; `step_multiplier` for sleeves outside the optimizer), or it trades about half as fast as it should. |

#### Benchmark-Relative Optimization with a Factor Risk Model

```python
from factorlab.portfolio.optimization import ConstrainedMeanVarianceOptimizer

optimizer = ConstrainedMeanVarianceOptimizer(
    risk_model=model,                                 # fitted FactorRiskModel, read as of the bar before each trade
    benchmark=benchmark_weights,                      # by asset, by (date, asset), or wide dates x assets
    tracking_error=0.04,                              # annualized, predicted
    groups=panel["industry"],
    group_bounds={"*": (-0.02, 0.02)},                # every industry within 2% of its benchmark weight
    factor_bounds={"momentum": (-0.1, 0.3), "size": 0.0},   # active exposures; a single number is a target
    max_active_weight=0.03,                           # per name, against the benchmark
    max_turnover=0.10,                                # one-way, per rebalance
    fully_invested=True, ic=0.05,
)
strategy = Strategy("active", pipeline, optimizer, rebal_freq="month_end")
results = BacktestEngine(strategy, panel).run_backtest()
results["optimizer_warnings"]                         # rebalances where a limit had to be relaxed, and by how much
optimizer.diagnostics_                                # last solve: predicted tracking error, exposures, group weights, turnover
```

Weight bounds and the budget are never relaxed. A `max_weight` below the benchmark weight of the largest names forces a large active position and can conflict with the tracking-error limit; for a benchmark-relative portfolio use `max_active_weight`.

---

### 5.9 Transaction Cost & Financing Models

Located in `factorlab.portfolio.cost_models`:

- `FixedCommissionModel(rate=0.0002)`: Proportional brokerage/exchange fee on dollar traded notional ($\sum_i \lvert \Delta w_i \rvert \cdot V_t$).
- `SpreadCostModel(spreads=..., default_spread=0.0004, half_spread_factor=0.5)`: Dynamic per-date, per-asset half-spread crossing cost driven directly by rolling `EDGE`, `RollSpread`, or `HighLowSpreadEstimator` panels.
- `SquareRootImpactModel(volatilities=..., adv=..., impact_coeff=0.10)`: **Almgren-Chriss** nonlinear market impact ($\eta \cdot \sigma_{i,t} \cdot \sqrt{Q_{i,t} / \text{ADV}_{i,t}} \cdot Q_{i,t}$, using unannualized daily volatility $\sigma_{i,t}$ and daily dollar ADV).
- `FundingCostModel(rates=..., mode="short_borrow" | "perp_funding")`: Accrues daily short-stock borrow fees on short weights ($\sum_{w_i < 0} \lvert w_i \rvert r_{i,t}^{\text{borrow}} V_t$) or bilateral perpetual futures funding payments per bar inside `BacktestEngine`.
- `TransactionTaxModel(rates={"MC.PA": 0.004, "ENEL.MI": 0.002})`: Tax on share purchases, charged per asset on every increase of a holding ($\sum_i \tau_i \max(\Delta w_i, 0) \cdot V_t$): the French, Italian and Spanish financial transaction taxes or UK stamp duty (`default_rate=0.005`). Sales are not taxed.
- `CompositeCostModel([...])`: Combines arbitrary execution and holding cost models; `BacktestEngine` automatically splits trade-time execution models from per-bar holding/funding models.

---

### 5.10 Strategy Specification, Causal Rebalancer & BacktestEngine

- `Strategy(name, data_pipeline, optimizer, cost_model, rebal_freq)` (`factorlab.strategy`): Declarative blueprint decoupling research definitions from simulation mechanics.
- `Rebalancer(config)` (`factorlab.execution`): Causal calendar & bar-cadence scheduler supporting `"daily"`, `"weekly"`, `"monday"`..`"sunday"` (with automatic market-holiday fallback), `"15th"`, `"month_start"`, `"month_end"` (strictly causal NYSE/24x7 business-day detection without peeking at future index timestamps), `"quarterly"`, `"yearly"`, or integer $k$-bar intervals.
- `BacktestEngine(config, data, initial_capital=1_000_000.0, ann_factor=252)` (`factorlab.backtesting`):
  - Fits stateful pipelines causally on the pre-evaluation warmup slice (automatically purging trailing unrealized $h$-period forward target rows for `IPCA`, `RandomFourierFeaturesRidge`, `SKLearnWrapper`, and fixed-window `OptimalICFactorCombiner`) and calls `optimizer.fit(rolling_returns)` strictly on trailing $[t - W, t - 1]$ data.
  - Freezes weights on halted/missing-price assets (`close` is `NaN`), deducts execution costs prior to return accrual, settles funding/short-borrow in cash equity without distorting share-notional weight drift, and guards against $\ge 100\%$ wipeout sign flips.
  - `run_backtest()` returns a dictionary containing `"account_value"`, `"returns"` (exact net return), `"gross_returns"`, `"pnl"`, `"funding_pnl"`, `"weights"` (post-drift held weights), `"target_weights"`, `"t-costs"`, and `"turnover"`.

---


#### Execution realism options (`BacktestEngine`)

All options default to the original behaviour; turn them on for results you intend to trade.

| Argument | Effect |
| :--- | :--- |
| `signal_lag=1` | Trades one bar after the signal is observed instead of at the same close. |
| `fill="next_open"` | Fills at the next bar's open: held weights earn the overnight gap, new weights earn open-to-close. Needs an `open` column. |
| `max_stale_bars=5, delisting_return=-0.30` | Writes off a held asset whose price has been missing for more than 5 bars at the given return, instead of freezing it at 0%. |
| `holiday_hold_bars=3` | Holds existing positions across single-exchange closures on multi-exchange panels (e.g. Eurozone local holidays) instead of liquidating and re-buying (and paying purchase taxes twice). |
| `tradable` column | Point-in-time universe membership. Assets flagged `False` get a zero target weight. |
| `max_participation=0.05` + `adv` column | Caps each trade at 5% of dollar ADV; the remainder is retried at the next rebalance (`results["unfilled_turnover"]`). |
| `min_trade_notional=50.0` | Skips trades below $50. Pair with `PerTradeCommissionModel(min_fee=1.0)` for small accounts. When this limit or `max_participation` holds back a sale of a long-only portfolio, its purchases are cut in proportion (the smallest are left out first), so that it never holds more than its money. |
| `refit_every=21, fit_window=None` | Walk-forward refit of stateful pipelines every 21 bars on past data only. Custom learned transforms declare `is_stateful = True`. |
| `strict=True` | Raises on any rebalance error. Otherwise errors are listed in `results["rebalance_failures"]` and a `RuntimeWarning` is emitted. |

Diagnostics added to `results`: `frozen_weight`, `unfilled_turnover`, `rebalance_failures`, `optimizer_warnings`, `delistings`.
Optimizers accept `max_leverage` to cap gross exposure after volatility targeting.

#### Strategy-level cross-validation (`BacktestEngine.run_cpcv`)

`run_backtest()` gives one path and one Sharpe ratio. For a strategy whose pipeline learns from data (an ML forecast, a PCA, a fixed-window IC combiner), `run_cpcv()` applies **Combinatorial Purged Cross-Validation** (López de Prado 2018, ch. 12) to the whole strategy and returns a distribution of out-of-sample Sharpe ratios.

1. The dates are cut into `n_splits` groups. For every combination of `n_test_splits` test groups, the fitted pipeline steps are trained on the other groups and produce signals for the test groups. Leading steps that learn nothing (rolling features, ranks, the forward-return target) are computed once on the full sample, so rolling windows never straddle a removed test period.
2. Training rows around each test group are purged, then embargoed. The default purge is `max(label horizon, 1) + signal_lag + (bars between rebalances - 1)`: a signal from the last test date is traded `signal_lag` bars later and held until the next rebalance, so that whole period must stay out of the training labels.
3. The out-of-sample signals are stitched into $\varphi = \frac{k}{N}\binom{N}{k}$ full histories, and each one runs through the complete simulation with the engine's optimizer, cost models and execution options.

| Argument | Effect |
| :--- | :--- |
| `n_splits=6, n_test_splits=2` | 15 fits and 5 paths. `10, 2` gives 45 fits and 9 paths. |
| `purge_bars=None`, `embargo_pct=0.01` | Bars dropped from training on each side of a test group (default above), and the share of dates dropped after it. |
| `log="median"` | With a `registry`: logs one trial per configuration, the path with the median Sharpe ratio. `"all"` logs every path, `None` nothing. |
| `n_jobs=1`, `keep_results=False` | Worker processes for fits and simulations; keep each path's full results and stitched signals in `result.path_results`. |

```python
reg = TrialRegistry("research/ml_alpha", ann_factor=252)
for alpha in (0.1, 1.0, 10.0):
    engine = BacktestEngine(make_strategy(alpha), data, verbose=False, ann_factor=252,
                            signal_lag=1, registry=reg, trial_params={"alpha": alpha})
    cv = engine.run_cpcv(n_splits=6, n_test_splits=2)   # CPCVResult, also in engine.cpcv_
    print(cv.summary())      # Sharpe mean / median / std / min / max across paths, share of paths <= 0
    print(cv.path_stats)     # one row per path: Sharpe, gross Sharpe, return, vol, drawdown, turnover, PSR
reg.summary()                # Deflated Sharpe Ratio across the configurations you tried
```

How to read it:

- The paths share one price history and overlapping training sets. Their spread shows how much the result depends on the training sample; it is **not** a standard error of the Sharpe ratio.
- CPCV models are also trained on data that comes after the test period, so a path is not a historical simulation. Use `run_cpcv()` to compare and tune strategies and a walk-forward run (`refit_every`) to report what was achievable in real time.
- The registry receives one real path per configuration rather than the average of the paths: averaging imperfectly correlated paths lowers volatility but not the mean and would overstate the Sharpe ratio.
- A pipeline without fitted steps has nothing to cross-validate; `run_cpcv()` then returns the single `run_backtest()` path with a warning.
- Features of later training rows can still contain test-period prices when a feature window is longer than the purge plus the embargo. Raise `embargo_pct` if your model could exploit that.

`examples/strategy_cpcv_calibration.py` checks the estimates on simulated panels where the true out-of-sample Sharpe ratio is known (10 assets, 750 bars, a 5-nearest-neighbour model on persistent characteristics and 5-day labels, daily rebalancing, no costs; 40 samples per case, standard error of each mean about 0.1):

| Sharpe estimate | No skill (truth 0) | Skill (truth 1.22) | RMSE, no skill / skill |
| :--- | :---: | :---: | :---: |
| In sample | 15.33 | 15.99 | 15.34 / 14.78 |
| Walk-forward, `refit_every=21` | -0.16 | 1.08 | 0.65 / 0.71 |
| `run_cpcv(purge_bars=0, embargo_pct=0)` | 0.33 | 1.54 | 0.70 / 0.75 |
| `run_cpcv()` | 0.03 | 1.26 | 0.62 / 0.66 |

Without purging, CPCV is biased upward by about 0.3 Sharpe (paired difference 0.30, standard error 0.03); with the default purge it is unbiased within the simulation noise. Walk-forward is also unbiased within noise. CPCV does not make the estimate much more precise here: with 2.5 years of data the Sharpe ratio has a sampling error of about 0.65 whichever way it is measured. What it adds is an out-of-sample test over the whole sample and the spread across paths (0.41 on average).

---

### 5.11 Institutional Performance Analytics, Euler Attribution & Fama-MacBeth

Located in `factorlab.analytics` and `factorlab.research.sota`:

- **`Metrics` (`fixed`, `rolling`, or `expanding` windows):**
  - *Return & Risk:* `cumulative_returns()`, `annualized_return()`, `annualized_vol()`, `max_drawdown()`, `drawdown()`, `conditional_drawdown_risk()` (CDaR), `value_at_risk()`, `expected_shortfall()`, `skewness()`, `kurtosis()`, `tail_ratio()`, `stability()`.
  - *Risk-Adjusted Ratios & Trade Stats:* `sharpe_ratio()`, `sortino_ratio()` (exact Sortino & Price 1994 LPM2), `calmar_ratio()`, `omega_ratio()`, `profit_factor()`, `payoff_ratio()`, `winning_percentage()`, `alpha()`, `beta()`, and single-window **Treynor & Black (1973)** `appraisal_ratio()`.
  - *Multiple-Testing & Overfitting Statistics:*
    - `probabilistic_sharpe_ratio(benchmark_sr=0.0)` (**PSR**, accounting for non-normal skewness $\hat{\gamma}_3$ and kurtosis $\hat{\gamma}_4$).
    - `deflated_sharpe_ratio(n_trials=M, sr_std=...)` (**DSR**, adjusting benchmark SR for expected maximum across $M$ trials via Euler-Mascheroni false-strategy theorem).
    - `minimum_track_record_length(returns, benchmark_sr=0.0, confidence=0.95)` (**MinTRL** in observations).
    - `probability_of_backtest_overfitting(returns_matrix, n_splits=8)` (**CSCV PBO**, computing exact rank-logit distribution across $\binom{S}{S/2}$ combinatorially symmetric partitions).
    - `romano_wolf_stepdown(returns_matrix, benchmark_sr=0.0, n_boot=500, block_mean_len=10)` (**Romano & Wolf 2005, 2016** studentized **Politis-Romano** stationary block-bootstrap stepdown FWER $p$-values, Holm-Bonferroni FWER $p$-values, and **Harvey, Liu & Zhu 2016** BHY FDR $q$-values across correlated strategies).
- **`Performance` (Multi-Factor Exposure & Exact Euler Attribution):**
  - `get_table(metrics="all" | "key_metrics" | "ratios" | "risks", rank_on="Sharpe ratio")`: Formatted summary tear-sheet table.
  - `compute_factor_exposure(factors_are_excess=True)`: Multivariate OLS factor betas, annualized alpha, and $R^2$.
  - `risk_return_attribution(factors_are_excess=True)`: Exact additive annualized return decomposition ($\sum_k \beta_k \bar{f}_k + \alpha \equiv \bar{r}_p$) and **Euler variance risk attribution** ($\sum_k \frac{\beta_k \text{Cov}(f_k, r_p)}{\text{Var}(r_p)} + \frac{\text{Cov}(\varepsilon, r_p)}{\text{Var}(r_p)} \equiv 1$).
- **`attribute_performance` (Holdings-Based Attribution with Errors, `docs/performance_attribution.md`):**
  - Splits the return of a history of weights, day by day and without a rest, into the factors of a fitted `FactorRiskModel`, specific return and trading (**Paleologo 2025, ch. 14**), with the error of the split, the error over time, a nested split for factors that move together, and the specific return as selection, sizing and timing. `drifted_weights` gives the weights between two trades.
  - `factor_day`, `split_day` and `link_parts` do the same for a single day and add the days up without a rest (after **Frongello 2002**), for results that are booked elsewhere, such as an account with funds, currencies and fees.
- **Capital (`growth_optimal_volatility`, `drawdown_odds`, `drawdown_control_exposure`, `smallest_account`):**
  - The volatility a measured Sharpe ratio deserves, the odds of a fall of each size for a strategy that works, the drawdown rule of **Grossman & Zhou (1993)** and the account at which fixed fees eat the gain.
- **`FactorModel` (Panel & Cross-Sectional Econometrics):**
  - `pooled_regression(multivariate=True)`: Pooled OLS with date-clustered standard errors on `(date, ticker)` panels and HAC standard errors on single time series.
  - `fama_macbeth_regression(min_obs=12, multivariate=True, add_intercept=True)`: Two-pass **Fama & MacBeth (1973)** cross-sectional risk-premia estimation with **Newey-West Bartlett HAC** standard errors and $t$-statistics.

#### Trial Registry & Selection-Bias Control (`factorlab.research`)

The best of many backtests looks good even when none has skill. `TrialRegistry` records every variant you run so the corrections use the real trial set instead of a guessed `n_trials`.

| Component | Description |
| :--- | :--- |
| `TrialRegistry(path=None, ann_factor=252)` | Logs each trial's returns and configuration (in memory, or on disk as `trials.json` plus one CSV per trial). A trial is identified by its name and parameters, so re-running a configuration (also on a longer sample) does not count twice; if the same name and parameters come back with different returns, the run is kept as a separate trial and a warning says the parameters do not tell them apart. `BacktestEngine(..., registry=reg)` logs every run automatically with a fingerprint of the strategy, optimizer, cost models, pipeline and execution options, and `factor_param_grid_search(..., registry=reg)` / `strategy_param_grid_search(..., registry=reg)` log every grid point. |
| `registry.log_cpcv(result)` | Records a `run_cpcv()` result (done automatically when the engine has a `registry`): the median-Sharpe path as one trial, or every path with `which="all"`. |
| `registry.summary()` | One row per trial: Sharpe, **PSR**, **DSR**, Romano-Wolf $p$-value and BHY $q$-value, with the effective number of trials, the expected maximum Sharpe of unskilled trials and **PBO** in `.attrs`. |
| `effective_n_trials(returns_matrix, method="mc")` | Independent trials among correlated ones. Default `"mc"`: the number of independent trials with the same expected best Sharpe ratio, simulated from the correlation between trials. Also `"onc"` (cluster count, **López de Prado & Lewis 2019**), `"avg_corr"` (**Bailey & López de Prado 2014**) and `"raw"`. |
| `deflated_sharpe_table`, `expected_max_sharpe` | Deflated Sharpe Ratio of every trial. The benchmark is the best Sharpe ratio expected from these trials if none had skill: simulated from their correlation by default, or the False Strategy Theorem formula with one of the trial counts above. `examples/trial_count_calibration.py` measures how close each choice is to the truth. |
| `sharpe_difference_test(returns_a, returns_b, method="hac" \| "bootstrap")` | **Ledoit & Wolf (2008)** test of equal Sharpe ratios, robust to fat tails, serial correlation and correlation between the two strategies. |
| `registry.simultaneous_bounds()` | Lower bounds on the true Sharpe ratio of every trial that hold for all of them at once, from the bootstrap distribution of the largest error: usable where the Rademacher bounds are far too wide (section 5.16). |
| `registry.sharpe_inference()`, `registry.shrunk_sharpe()`, `registry.rademacher()` | The 2026 Sharpe ratio inference (standard error with skewness, kurtosis and serial correlation, minimum track record, power, false discovery rate), the empirical-Bayes shrunk Sharpe ratio of every trial and the Rademacher bounds on all trials at once (section 5.16). |

```python
from factorlab.research import TrialRegistry, sharpe_difference_test

reg = TrialRegistry("research/momentum_study", ann_factor=252)
for lookback in (63, 126, 252):
    engine = BacktestEngine(make_strategy(lookback), data, verbose=False, ann_factor=252,
                            registry=reg, trial_params={"lookback": lookback})
    engine.run_backtest()

table = reg.summary()               # best Sharpe first, with PSR / DSR / Romano-Wolf / BHY
print(table.attrs["n_effective"], table.attrs["expected_max_sharpe"], table.attrs["pbo"])
print(sharpe_difference_test(reg.returns_matrix()[table.index[0]], reg.returns_matrix()[table.index[1]]))
```

---

### 5.12 Publication-Quality Visualization

Located in `factorlab.visualization` (bundled with `Lato`, `Roboto`, `NotoSans`, `LibreFranklin`, `OpenSans`, `SourceSans3`, and `SpaceGrotesk` fonts; fully compatible with headless `Agg` servers and interactive notebooks):

- `plot_series`: Multi-strategy cumulative wealth, rolling Sharpe, or drawdown curves.
- `monthly_returns_heatmap`: Calendar year $\times$ month compounded simple/log return table (%).
- `plot_bar`: Vertical or horizontal factor ICIR, attribution, and exposure bar charts.
- `plot_heatmap`: Correlation, covariance, and double-sort performance matrices.
- `plot_scatter`: Cross-sectional alpha vs. realized forward return scatter plots (`linear`, `robust`, `lowess`, or `logistic` regression fits).
- `plot_table`: Publication-styled performance tear-sheet figure renderer supporting both `Index` and `MultiIndex` headers.

Research charts (`factorlab.visualization.research`, each returns `(fig, ax)` or `(fig, axes)`):

- `plot_drawdown`, `plot_rolling_sharpe`, `plot_return_distribution` (value-at-risk and expected shortfall against a normal curve), `plot_strategy_tearsheet` (one page: headline numbers, growth against a benchmark, drawdown, rolling Sharpe, calendar-month returns).
- `plot_ic_series` (daily IC, rolling mean and cumulative IC), `plot_ic_decay`, `plot_quantile_returns`, `plot_factor_evidence` (t-statistic per factor, the ones passing a multiple-testing correction picked out).
- `plot_signal_heatmap`, `plot_signal_changes` (the assets whose signal moved most between two dates).
- `plot_weights_history` (stacked weights, small holdings summed into "Other"), `plot_risk_contributions`, `plot_correlation_matrix` (optionally clustered), `plot_regime_timeline` (a price with stress periods shaded and the indicator behind the flag).

The research charts share one colour system: a fixed categorical order of at most eight series, one hue for magnitude, red-grey-blue for signed values, one y-axis per panel, and a legend or direct labels so that identity never depends on colour alone.

`HtmlReport` builds a self-contained HTML page (headings, status lists, key figures, tables, figures embedded as PNG) that can be emailed or archived as one file.

---

### 5.13 Free Equity Data Layer & Survivorship-Bias Controls

Located in `factorlab.data.sources` and `factorlab.data.universe`. Everything here uses free public sources and returns the library's `(date, ticker)` panel. Only the two sources of delisted prices, Tiingo and Massive, need an API key (free accounts). No new dependency is required (HTTP uses the standard library; reading the Wikipedia tables needs `lxml`).

| Component | Source | What it gives |
| :--- | :--- | :--- |
| `EdgarClient.fundamentals` | SEC EDGAR `companyfacts` | Reported fundamentals **keyed on the filing date**. A figure enters the panel one business day after it was filed, a restatement only from the day it was filed, and nothing is ever back-filled. Flows are trailing-twelve-month totals built from what each 10-K/10-Q actually contained. Works for delisted companies (by CIK). |
| `EdgarClient.sic_codes` + `sic_to_industry` | SEC EDGAR `submissions` | SIC code for live and dead companies, mapped to SIC divisions, Fama-French 12 (built in) or any Fama-French scheme. |
| `EdgarClient.filer_universe` | SEC EDGAR `full-index` | Point-in-time universe of every company filing 10-K/10-Q reports, **including those that later failed, were acquired or deregistered**. |
| `fetch_sp500_universe` | Wikipedia | S&P 500 membership through time, removed companies put back. |
| `KenFrenchLibrary` | Ken French data library | Fama-French 3/5 factors, momentum, reversal, industry portfolios and industry definitions. CRSP-based, so free of survivorship bias: the natural benchmark. |
| `FinraClient`, `FinraApiClient`, `finra_short_panel` | FINRA (website files without a key, or the official query API with a free credential; read the terms of use) | Daily short-sale volume of off-exchange trades (from August 2018) and twice-monthly short interest (from December 2017), put on a panel as they were known: the daily file on its own date, short interest from the 8th business day after settlement. The API holds short interest from December 2017 and the last 12 months of daily volume. `trace_finra_symbols` follows a company through its ticker changes. Feeds the five `shorting` factors of the catalogue (section 5.16). |
| `SecInsiderClient`, `insider_panel` | SEC Insider Transactions Data Sets (no key) | Open-market trades of officers and directors since 2006, without those who trade by habit or under a plan; insiders who broke a yearly habit. Each value counts from the session after the filing. |
| `Sec13FClient`, `fund_books`, `focused_managers`, `fund_ownership_panel` | SEC Form 13F Data Sets (no key) | What every large investment manager holds, quarterly since mid-2013, summed up for managers that behave like hedge funds. A quarter counts from the session after the reporting deadline. |
| `SecFailsClient`, `match_cusips` | SEC fails-to-deliver files (no key) | A CUSIP-to-ticker map without a licence: a pair is accepted when the closing prices of both agree. |
| `company_prices`, `companies_of_cusips`, `SecInsiderClient.issuers` | SEC fails-to-deliver files and insiders' forms (no key) | Closing prices of **US companies since July 2009, dead ones included**: 12,163 companies from 2013 to 2026, one share class each, with splits and dividends from Massive's free plan. On about two days in five, so for monthly tests. Traps and accuracy: `docs/free_data_layer.md`. |
| `FredClient` | FRED (CSV endpoint without a key, or the API with a free `FRED_API_KEY`, which is the host that answers from a cloud machine) | Treasury yields and a per-period risk-free rate; `macro_levels()` reads the ten-year yield, the oil price and the broad dollar index (`US_MACRO_SERIES`) for the macro sensitivities of section 5.7. The key is sent as a query parameter only and is kept out of cache file names and error messages. |
| `EcbClient` | ECB Data Portal (no key) | The euro short-term rate as the euro risk-free rate, published-next-morning lag applied, EONIA minus 8.5 basis points before October 2019, negative values kept; any other series of the portal; `macro_levels()` reads the ten-year AAA euro-area yield and the dollars a euro buys (`EURO_MACRO_SERIES`). |
| `EquityMarket`, `US_LARGE_CAP`, `US_SECTOR_LEADERS_50`, `EUROZONE_LARGE_CAP` (`factorlab.data`) | Library | What a pipeline needs to know about one market (`"us"`, `"us_50"`, `"eurozone"`): stocks with sector and country, benchmark fund, style funds, risk-free source, reporting lags, currencies, trading-calendar rule, purchase taxes. |
| `fetch_yahoo_pit_fundamentals` | Yahoo Finance statements + FX | 35 balance-sheet, income-statement, and cash-flow concepts plus earnings dates, with EU/US publication lags, 4-quarter and 2-period semi-annual IFRS TTM aggregation, positive cash-outflow normalization, split-aligned share counts, and IAS 21 FX translation into the share-price currency. |
| `fetch_yfinance_prices` | Yahoo Finance | Daily OHLCV, dividends, splits and a `split_factor` that recovers the traded price. **Survivors only.** |
| `TiingoClient` | Tiingo (free key, `TIINGO_API_KEY`) | Daily prices back to the 1960s **including delisted stocks**, with dividends and splits. Cannot serve a company whose ticker was later reused. 50 requests an hour; one request per ticker, cached. |
| `MassiveClient` | Massive, formerly Polygon.io (free key, `MASSIVE_API_KEY`) | Daily prices of every US stock, delisted included, for the last two years; the list of delisted tickers; the whole market for one day in one request. 5 requests a minute. |
| `fetch_delisting_aware_prices` / `delisting_aware_price_loader` | Yahoo, Tiingo, Massive | Yahoo first, then Tiingo and Massive for the stocks Yahoo no longer has. Drops prices of a later company that took over a ticker, by the dates and by the company name, and records the source of every ticker. |
| `factorlab.data.share_basis` | Library | Tells spin-offs from share splits in a split list. Yahoo puts both in one column (General Electric, 2 April 2024: 1.253), and a spin-off changes no share count. Also reads which splits a filed share count includes already: accounts filed after a split state new shares. Used for `mkt_cap`, for the column `share_factor` and by the factors on share issuance; rules and limits in `docs/free_data_layer.md`. |
| `load_us_equity_panel` / `build_equity_panel` | all of the above | One panel: prices, point-in-time fundamentals, `mkt_cap` that is right through splits and spin-offs, `sic`, `industry`, `in_universe`, `rf`, with the survivorship audit attached. |

**Survivorship bias is handled explicitly, never silently:**

- `PointInTimeUniverse` stores membership as `[start, end)` intervals per asset and keeps departed members forever. It answers `members(date)`, `mask(panel.index)` and `ever_members(start, end)`, and refuses dates outside its records rather than guessing. `UniverseFilter` applies it inside a `Pipeline`.
- `audit_survivorship(panel, universe)` compares prices with the membership history and reports how many departed members have no price, date by date. It raises a `SurvivorshipBiasWarning` (or a `SurvivorshipBiasError` with `on_bias="raise"`) whenever the data is survivor-only. Every loader runs it and stores the report in `panel.attrs["survivorship"]`.
- A plain list of tickers is accepted but is flagged for what it is, a list of survivors, and always triggers the warning.

```python
from factorlab.data.sources import EdgarClient, FredClient, fetch_sp500_universe, load_us_equity_panel

universe = fetch_sp500_universe(start="2010-01-01")           # index as it stood on each date
edgar = EdgarClient(user_agent="Your Name you@example.com")   # or set SEC_USER_AGENT; the SEC requires it
rf = FredClient().risk_free_rate("2015-01-01")

panel = load_us_equity_panel(universe, "2015-01-01", edgar=edgar, risk_free=rf)
# SurvivorshipBiasWarning: ... N of M departed members have no price ...
print(panel.attrs["survivorship"].summary())

# With TIINGO_API_KEY and MASSIVE_API_KEY set, most of the delisted members get their prices back:
from factorlab.data.sources import delisting_aware_price_loader
panel = load_us_equity_panel(universe, "2015-01-01", edgar=edgar, risk_free=rf,
                             price_loader=delisting_aware_price_loader(universe))
print(panel.attrs["source_counts"])                           # tickers per source, and still missing

investable = panel[panel["in_universe"]]                      # each day's actual index members
book_to_market = investable["book_equity"] / investable["mkt_cap"]
```

**What free data cannot do, stated plainly:**

- Yahoo Finance has no prices for delisted companies: 212 of the 322 companies that left the S&P 500 since 2010. With Tiingo and Massive, 231 of the 322 have prices on at least 90% of the days they were members, 12 on fewer and 79 on none (reused tickers, and stocks delisted before Tiingo's coverage begins). Five tickers Yahoo answers for and four Tiingo answers for are another company today; they are recognised by the company name and left out. The audit measures what is left. Details and measurements: `docs/free_data_layer.md`.
- A stock's prices stop on its last trading day. Only for bankruptcies that went on trading off-exchange do the prices contain the final loss.
- The SEC's ticker list covers currently listed companies only, so dead companies are identified by CIK.
- SIC codes are the codes on file today, not a history. XBRL fundamentals start in 2009-2011.
- The Wikipedia change log is reliable from about 2000 and uses the tickers of the time.
- FRED serves the latest vintage, by CSV or by API: fine for market rates and prices, which are not revised, not for revised macro series. Its oil price comes about a week late, and the dollar index is a noon rate, so the macro sensitivities use returns of five bars.

---

### 5.14 Signal Monitor & Daily Report

Located in `factorlab.research.signal_monitor` (guide: `docs/daily_signal_report.md`). It answers three questions for a run made every day: which factors have evidence behind them, what the signal says today, and what changed since the last run.

- `factor_evidence`: rank IC of every factor against realised forward returns only (the last `horizon` days are never scored), Newey-West t-statistic with `horizon - 1` lags, and Benjamini-Yekutieli false-discovery-rate q-values across all the factors tested.
- `signal_snapshot` / `signal_changes`: ranking on the latest date, long and short groups, and the moves in score and rank over 1, 5 and 21 trading days.
- `build_signal_report`: compares today with the stored summary of the previous run and lists what is new: factors that started or stopped passing, names that entered or left a group, a regime change, stale data, and history that was revised after the fact. Every verdict carries the number of consecutive runs it has held, because a daily check is a sequence of tests.
- `write_signal_report`: writes `latest.html` (self-contained), `whats_new.md`, `latest.json` and the state file `signal_state.json` that the next run compares itself with.
- `build_signal_report(risk_model=...)`: with a fitted `FactorRiskModel` the report also gives the predicted volatility of the long-short portfolio of today's two groups, each equally weighted (`long_short_weights`), and where it comes from: market, sectors, countries, styles and stock-specific risk as shares of the predicted variance, and the factors that add most or offset most (`signal_risk`). A move of more than a quarter since the previous run (`risk_change`) is listed as new. When the model has no forecast for a held stock on the day, the report uses the latest of the five dates before on which every stock has one, and says so.

```python
from factorlab.research import build_signal_report, load_signal_state, previous_summary, write_signal_report

state = load_signal_state("reports/signal_state.json")
report = build_signal_report(panel[factor_cols], panel["fwd_ret_21"], score="composite_alpha",
                             horizon=21, previous=previous_summary(state, as_of=None))
print(report.to_markdown())
write_signal_report(report, "reports")
```

The evidence is in-sample and the daily check is repeated, so a factor that has just started passing is a candidate, not a finding. Strategy-level validation stays with `run_cpcv`, the `TrialRegistry` and the Deflated Sharpe ratio (section 5.11).

**Evidence that may be read every day** (`factorlab.research.anytime`, guide: `docs/anytime_valid_evidence.md`). A t-statistic or a 95% band is valid for one look at a sample of fixed size; read after every day it is passed by chance sooner or later (in 42% of simulated ten-year records without skill). Testing by betting (Ville 1939; Shafer 2021; Waudby-Smith & Ramdas 2024) gives numbers that hold on every day at once, for any distribution of bounded observations:

- `betting_test(x, null_mean, lower, upper)`: the capital of a bettor who stakes against the null at fair odds. The chance that it ever reaches `1 / alpha` is at most `alpha`, so `e_value` can be read daily and `p_value` survives any stopping rule. Bets: a mixture of constant bets (default), the estimated Kelly bet (`"agrapa"`), or your own predictable bets (`betting_log_wealth`).
- `betting_confidence_sequence`: a band for the mean that holds on all dates at once, by inverting the test on a grid.
- `variance_forecast_test(returns, predicted_vol)`: is risk under-predicted? Exact with fat tails; flags a volatility 30% above the forecasts in about 100 days.
- `observations_to_decision(effect, sd)`: `2 ln(1 / alpha) sd^2 / effect^2`, the length of record needed. For a daily return that is `5.99 / SR^2` years: 24 years at an annual Sharpe ratio of 0.5, 6 at 1.0, 1.5 at 2.0.

```python
from factorlab.research import betting_test, betting_confidence_sequence

# x: one observation per day in [-1, 1], e.g. a return over 8 times the volatility of the 63 days before
test = betting_test(x, null_mean=0.0, lower=-1.0, upper=1.0)           # null: the strategy earns nothing
print(test.e_value, test.p_value, test.first_rejection)
band = betting_confidence_sequence(x, -1.0, 1.0).iloc[-1]              # valid on every day at once
```

`factorlab.research.paper_portfolio` (the ledger behind `--paper` of the daily alpha example) records the series these tests need and `evidence_summary` reports them: each day's return of the beta-neutral long-short portfolios of the scores stored on the previous 21 trading days (`score_portfolio_weights`), and each day's return and active return of the account over the risk predicted for it. The evidence is a return and not a rank IC for a measured reason: on four years of out-of-sample history of the US and Eurozone runs the composite ranked returns on calm days and failed on the fifth of days with the widest moves, so the t-statistic of the mean daily rank IC (3.9 and 1.6) stood two to three times above that of what the scores earned (1.6 and 0.7).

`replay_evidence(scores, total_returns, betas=...)` runs the same daily step over a history of scores and returns the observations, the summary and the mean return by fifth of days from calm to wide; the daily alpha example prints it for its own walk-forward composite as "Forecast history check", so a new paper portfolio starts next to what a ledger kept through the backtest would hold. That number is a backtest of today's code on today's universe and no track record: it gives the units, the size check and the kind of days the scores earn on.

### 5.15 Equity Factor Library, Factor Zoo Test & Combinations

Guide: `docs/equity_factor_zoo.md`. Three pieces that answer one question: which equity factors are still worth trading after costs, when many were tried?

**`factorlab.factors.library.equity`**: **145** equity factors computed on dense `dates x assets` arrays (the 132 of the last full run in about a minute and a half on 2.25 million rows): 8 textbook styles, 98 published SOTA anomalies (profitability, inventory productivity, gross-margin growth, retained-earnings-to-market, $q^5$ expected investment growth, capex/sales growth, Mohanram G-score, Ohlson & Campbell-Hilscher-Szilagyi distress risk, Beneish M-score, equity cash-flow duration, working-capital accruals, composite debt issuance, cash-flow volatility, DuPont asset-turnover change, asset tangibility, organization capital, cash-to-assets, dividend yield, issuance, value, momentum/trend/echo/anchoring/recency-of-52w-high/information-discreteness variants, abnormal intraday persistence, overnight-vs-intraday volatility ratio, asymmetric downside tail correlation, peer intraday momentum, big-firm industry lead, day-night beta spread, Kelly-Jiang tail-risk beta, Abdi-Ranaldo & Corwin-Schultz spreads, long-term reversal, MAX lottery demand, systematic coskewness, idiosyncratic skewness, Hou-Moskowitz price delay, volatility-of-volatility, relative downside beta, Amihud illiquidity & illiquidity shock, realized semibeta, signed jump asymmetry, salience theory, seasonality, earnings, peers, asymmetric residual reversal, short volume, short interest and days to cover from FINRA's files, and insiders' trades, fund ownership and breadth of ownership from SEC filings) and 39 novel FactorLab factors (agreement of funds, short sellers and insiders, abnormal short volume, short interest change, liquidity-confirmed breakout, elastic inventory momentum, salience-filtered momentum, panic-hedged momentum, peer overnight-intraday divergence, delayed information drift, clientele-confirmed value, margin-stability moat, self-funded growth efficiency, post-earnings conviction drift, confirmed fundamental-price momentum, crowding-adjusted momentum, drawdown recovery, low-volume reversal, cash-backed value, earnings stability ratio, intraday range efficiency, downside liquidity resilience, volatility-compressed breakouts, self-funded R&D capacity, Cash-ROIC momentum, balance-sheet runway expansion, smart-money intraday accumulation, cross-industry network lead, cash-conversion momentum, DuPont margin-turnover acceleration, stakeholder payout yield, volume-weighted momentum, residual peer lead, earnings gap/intraday reaction, and SEC XBRL filing red flags). The catalogue (`equity_factor_table()`) fixes the direction and the holding period of each factor before any test.

```python
from factorlab.factors.library.equity import compute_equity_factors, equity_factor_table, sec_filing_panel

factors = compute_equity_factors(panel, universe_col="in_universe", return_col="ret")   # one column per factor
filings = sec_filing_panel(EdgarClient(), {"AAPL": "0000320193"}, sessions)             # earnings dates, filing columns
```

`EdgarClient.filings` lists a company's filings with their acceptance time, which makes 8-K item 2.02 a free point-in-time earnings calendar. `EXTENDED_CONCEPTS` adds 17 fundamentals. `simulate_equity_panel` is a simulated market with every column the catalogue reads and one planted effect.

**`factorlab.research.evaluate_factor_zoo`**: trades every factor net of per-stock costs and a borrow fee, one bar after it is observed, logs each trial to the `TrialRegistry` and judges it against all trials: Benjamini-Yekutieli q-value, Romano-Wolf p-value, deflated Sharpe ratio, alpha against control factors, Sharpe ratio by market period, and a verdict (`holds`, `holds, explained by the controls`, `significant alone, not after correction`, `positive, not significant`, `fails`). With `risk_model=` every factor is traded as a hedged portfolio at constant forecast risk (section 5.17) instead of the quintile spread. The bootstrap is sized from the number of trials (`bootstrap_draws`).

**`factorlab.research.factor_combination`**: `equal_weight_composite`, `factor_momentum_composite`, `walk_forward_combination` (ridge in closed form or any scikit-learn regressor, refitted on days whose outcome was known before the refit, on the return rank or on labels of your own with `target=`, supporting multi-exchange `allow_closed_bars`), `cost_aware_ridge_combination` (pooled ridge regression of return ranks on factor ranks with a trade penalty weighted by the cost, shrinkage towards the published signs and a tilt towards the principal components that did well; called `cost_aware_sdf_combination` until December 2026, a name that still works), `random_feature_ridge_combination` (the same regression on random Fourier features of the ranks, after Didisheim, Ke, Kelly & Malamud 2024, with `n_draws` to average several draws of features; formerly `nonlinear_rff_sdf_combination`), and `principal_portfolios` (Kelly, Malamud and Pedersen 2023, with optional Frobenius singular-value shrinkage `singular_value_weighted=True`). A combination is a factor like any other and goes through the same test.

```python
from factorlab.research import TrialRegistry, evaluate_factor_zoo, walk_forward_combination

factors["combo_ridge"] = walk_forward_combination(factors, panel["ret"], horizon=21, universe=panel["in_universe"])
result = evaluate_factor_zoo(factors, panel["ret"], universe=panel["in_universe"], cost_bps=costs,
                             start="2016-01-04", controls=["size", "momentum", "book_to_price"],
                             registry=TrialRegistry("research/trials"))
print(result.table[["net_sharpe", "net_t", "alpha_t", "q_bhy", "verdict"]])
```

### 5.16 Sharpe Inference, Selection Controls, Adaptive Covariance & Portfolio Shrinkage

Guide: `docs/selection_shrinkage_adaptive_risk.md`, with formulas, what each addition shows on the point-in-time S&P 500 and what was checked against the papers.

| Module | What it adds | Reference |
| :--- | :--- | :--- |
| `factorlab.research.sharpe_statistics` | `sharpe_inference(returns)`: standard error of a Sharpe ratio with skewness, kurtosis and serial correlation, PSR, deflated PSR from the exact distribution of the best of `K` correlated trials, critical Sharpe ratio, minimum track record, power, planned and observed false discovery rate. `sharpe_inference_table` for a matrix of trials. | **López de Prado, Lipton & Zoonekynd (2026, *JPM*)** |
| `factorlab.research.data_snooping` | `rademacher_antiserum` (lower bounds on every trial at once, selection haircut apart from estimation error; `block` for overlapping periods), `simultaneous_bounds` (the same kind of bound at the size the errors have), `empirical_bayes_sharpe` (expected true Sharpe ratio of each trial from the dispersion of all), `storey_qvalues`, `easy_fdr_bound`. | **Paleologo (2025)**; **Chernozhukov, Chetverikov & Kato (2013, *AoS*; 2019, *REStud*)**; **Chen & Zimmermann (2020, *RAPS*)**; **Storey (2002)**; **Chen (2022)** |
| `factorlab.risk.minimum_variance` | `minimum_variance_test(models, returns)`: realised risk of the minimum-variance portfolio of each covariance model, unconstrained, long-only, and long-only with a weight cap and trading costs, with a block-bootstrap test of equal variances that keeps its size when volatility clusters, corrected for the chain of comparisons. | **Dom, Howard, Jansen & Lohre (2025, *QF*)**; **Ledoit & Wolf (2011)** |
| `factorlab.risk.dynamic` | `IteratedEWMA`, `CombinedIEWMA` (several half-lives weighted every day by recent likelihood), `FactorCovarianceOverlay` (the same forecast for the factor covariance of a fitted `FactorRiskModel`), `log_likelihood_regret`. | **Johansson, Ogut, Pelger, Schmelzer & Boyd (2023, *FnT Econometrics*)** |
| `factorlab.portfolio.optimization.epo` | `EnhancedPortfolioOptimizer` (`"epo"`), `epo_weights`, `select_epo_shrinkage`. | **Pedersen, Babu & Levine (2021, *FAJ*)** |
| `factorlab.research.portfolio_shrinkage` | `upsa_weights` (mixture of ridge portfolios by leave-one-out utility), `avg_upsa_mixture`, `three_fund_rule`, `walk_forward_portfolios` (six rules on one causal schedule). | **Kelly, Malamud, Pourmohammadi & Trojani (2026, *RFS*)**; **Ruelloux, Bongiorno & Challet (2025)**; **Lassance, Vanderveken & Vrins (2024, *JBES*)** |
| `factorlab.data.sources.finra`, `factorlab.factors.library.equity.shorting` | FINRA short-sale volume and short interest, point in time, and five factors on them. On the S&P 500 since 2018 none holds after costs (`docs/short_selling_factors.md`). | **Diether, Lee & Werner (2009, *RFS*)**; **Asquith, Pathak & Ritter (2005, *JFE*)**; **Hong, Li, Ni, Scheinkman & Yan (2015)** |
| `factorlab.data.sources.sec_insiders`, `sec_13f`, `sec_fails`, `factorlab.factors.library.equity.ownership` | Insiders' trades and managers' holdings, point in time, and seven factors on them, one of them new. On the S&P 500 none passes; `abnormal_fund_ownership` comes closest (`docs/ownership_factors.md`). | **Cohen, Malloy & Pomorski (2012, *JF*)**; **Hong & Li (2019, *JFQA*)**; **Chen, Da & Huang (2019, *RFS*)**; **Antón, Cohen & Polk (2021)**; **Chen, Hong & Stein (2002, *JFE*)** |

```python
from factorlab.research import sharpe_inference, simultaneous_bounds, empirical_bayes_sharpe, walk_forward_portfolios
from factorlab.risk import FactorCovarianceOverlay, RollingCovariance, minimum_variance_test

sharpe_inference(strategy_returns, n_trials=120, avg_correlation=0.04)      # one Sharpe ratio, fully qualified
empirical_bayes_sharpe(returns_matrix).attrs["shrinkage_factor"]            # share of a t-statistic expected to survive
simultaneous_bounds(returns_matrix, ann_factor=252)["lower_bound"]           # valid for all trials at once
models = {"ledoit_wolf": RollingCovariance(returns, "ledoit_wolf", window=504), "factor_model": model,
          "factor_model_adaptive": FactorCovarianceOverlay(model)}
result = minimum_variance_test(models, returns, start="2016-01-01", step=21, costs=costs)
result["summary"], result["tests"]
```

On the point-in-time S&P 500 from 2016 to December 2026: fat tails and serial correlation move the standard error of the 120 factors' Sharpe ratios by 2% at the median, and the binding problem is power (eleven years detect a true annual Sharpe ratio of 0.5 about half of the time). The dispersion of the 120 t-statistics is below what noise alone gives, so the empirical-Bayes shrinkage is total and no factor passes the Rademacher bound. Six portfolio rules on the factor returns before costs are within one standard error of each other (Sharpe ratio 0.07 for equal weights, 0.45 for the three-fund rule), and combining returns net of costs is a trap that the guide explains. In the minimum-variance test of eight risk models, shrinkage is worth 70 points of volatility in the unconstrained portfolio and nothing once it is long-only, while a covariance that adapts to the market helps: a plain exponentially weighted covariance lowers the variance of the long-only portfolio by 13% and of the capped one by 4% against the sample covariance (Holm-adjusted p 0.048 and 0.021). The adaptive factor covariance lowers them by 8% and 4% against the plain factor model, which a test that keeps its size under volatility clustering does not yet tell from noise long-only (p 0.21) and finds at p 0.03 before and 0.14 after the adjustment for seven comparisons in the capped portfolio.

### 5.17 Forecasts Outside the Risk Model, Portfolios with Few Names & Constraint Attribution

Guide: `docs/portfolio_alignment_few_names.md`, with the comparison of the library's optimizers with those of skfolio (which of its methods are worth having, and which are not), formulas, results on the point-in-time S&P 500 and limits.

| Tool | What it does | Reference |
| :--- | :--- | :--- |
| `factorlab.risk.alignment_test` | Does the risk model see the risk of the portfolio a forecast leads to? Realised over predicted volatility of the part of the forecast outside the factors, next to the same number for random signals of the same shape. | **Lee & Stefek (2008, *JPM*)** |
| `factorlab.risk.AlphaAlignedRiskModel` | Wraps a fitted `FactorRiskModel` and charges the missing variance, estimated from past returns only, along the forecast (`mode="alpha"`) or in every direction outside the factors (`"orthogonal"`, default). | **Saxena & Stubbs (2013, *J. Risk*)** |
| `ConstrainedMeanVarianceOptimizer(max_names=, min_position=)` | At most `k` names, positions of zero or at least `m`, with all other limits in force: a relaxation that uses specific risk to bound every possible choice, and a local search. `diagnostics_["names_gap"]` is the most that any other choice could add. No separate mixed-integer solver. | **Bertsimas & Cory-Wright (2022)**; **Frangioni & Gentile (2006)** |
| `optimizer.names_frontier(...)` | What 5, 10, 20 ... names cost in utility and save in fees, for an account of a given size and a flat fee per order. | |
| `optimizer.attribution()` | Splits the portfolio into the part the forecasts want and one part per constraint and cost; shadow prices, transfer coefficient, implied forecasts, realised return of each part. | **Stubbs & Vandenbussche (2010, *JPM*)**; **Clarke, de Silva & Thorley (2002, *FAJ*)** |

```python
from factorlab.risk import AlphaAlignedRiskModel, alignment_test
from factorlab.portfolio.optimization import ConstrainedMeanVarianceOptimizer

alignment_test(model, {"my_signal": scores_history})             # ratio above its controls: the model misses risk of this signal
optimizer = ConstrainedMeanVarianceOptimizer(
    risk_model=AlphaAlignedRiskModel(model, scores_history), benchmark=benchmark, fully_invested=True,
    risk_aversion=3.0, max_weight=0.10, ic=0.02, max_names=20, min_position=0.02,
)
weights = optimizer.fit(returns).transform(scores, current_weights)
optimizer.diagnostics_["names_cost"], optimizer.diagnostics_["names_gap"]
optimizer.names_frontier(scores, current_weights, names=(5, 10, 20, 30), order_fee=3.95, account=20_000)
report = optimizer.attribution()
report.summary, report.shadow_prices, report.transfer_coefficient
```

On the point-in-time S&P 500 from 2016 to December 2026: the part of nine signals and two combinations of them outside the factors realises 1.12 to 1.66 times its predicted volatility under the model with 49 industries and 18 styles, against 1.02 for random signals. In twelve kinds of portfolio the realised active volatility is 1.06 to 1.84 times the forecast with the model alone and 1.00 to 1.28 with the correction, and closer to 1 in all twelve; the returns do not differ. With ten names the certified portfolio has 10% less active variance than keeping the ten largest weights and solving again (p 0.04); from twenty names up that shortcut is as good. An index portfolio of 20 to 50 names tracks with a third less variance than one of the largest companies.

### 5.18 Hedged Labels & Hedged Portfolios for Machine Learning

Guide: `docs/hedged_learning.md`, with the formulas, the main variants that were tried, and what each step is worth on the S&P 500 and on 195 Ken French portfolios since 1966.

| Function (`factorlab.research`) | What it does | Reference |
| :--- | :--- | :--- |
| `hedged_labels(returns, risk_model)` | The label a hedged portfolio is paid for: the forward return with market and beta (or any factors of the risk model) taken out, in units of the stock's own risk | **Kozak & Nagel (2023)**, Gehling (2026, not refereed) |
| `hedged_portfolio_weights(scores, risk_model)` | The matching portfolio: no exposure to the hedge factors, constant forecast volatility. What it earns is the covariance of the score with the label (exact before both are rescaled and cut every day) | **Ledoit, Wolf & Zhao (2019)** for single anomalies |
| `constant_risk_weights(weights, risk_model)` | Any table of weights, each day's portfolio resized to the same forecast volatility | **Barroso & Santa-Clara (2015)** |
| `design_ladder(scores, returns, risk_model)` | The same scores through six portfolios that change one thing at a time, net of costs, with a paired test for every step | FactorLab |
| `walk_forward_combination(..., target=labels)` | The walk-forward ridge or any scikit-learn regressor on labels of your own | FactorLab |
| `evaluate_factor_zoo(..., risk_model=model)` | Every factor tested through its hedged portfolio instead of the quintile spread | FactorLab |
| `net_portfolio_returns(weights, returns, trade_rate=0.05)` (`factorlab.factors.analysis`) | Any table of weights through the cost accounting of `net_factor_returns`; with `trade_rate` only that share of the gap to the newest target is traded on every bar (also in `net_factor_returns` and `evaluate_factor_zoo`) | **Gârleanu & Pedersen (2013)** |

```python
labels = hedged_labels(panel["ret"], risk_model, horizon=21, lag=1, universe=panel["in_universe"])
score = walk_forward_combination(factors, panel["ret"], target=labels, horizon=21, lag=1, universe=panel["in_universe"])
ladder = design_ladder({"return rank": old_score, "hedged label": score}, panel["ret"], risk_model, cost_bps=costs)
ladder.table, ladder.steps
```

On the point-in-time S&P 500 from 2016 to December 2026, after costs, a ridge regression on the 132 factors goes from a Sharpe ratio of -0.25 (return ranks, rank weights) to 0.25 (hedged label, hedged portfolio at constant risk, traded slowly; difference 0.50, standard error 0.24), boosted trees from 0.10 to 0.33 (0.23, standard error 0.23). On 195 Ken French portfolios the ridge regression goes from 0.77 to 1.87 since 1966 (standard error 0.12) and from 0.07 to 0.41 since 2000 (standard error 0.14). On the S&P 500 the hedged label and constant risk do most of it. On the long sample constant risk, the hedge and the size of the scores did it before 2005 and the label added nothing after 2000; since 2005 the one thing that helps and can be told from noise is trading less, by moving part of the way or by holding longer, and it is worth more the dearer the trading is. Sizing by specific risk costs 0.10 there and nothing on single stocks. It is not a strategy: every long-short version loses money on the S&P 500 after June 2021. For the 132 single factors the hedged portfolio finds more before costs (mean Sharpe ratio 0.11 against 0.03 for the quintile spread, standard error of the gain 0.03) and pays it away in turnover; traded slowly, at 2% of the gap a day, the means after costs are 0.04 and -0.01, a difference of 0.05 with a standard error of 0.03. No factor holds after the correction in any version.

### 5.19 Short Lists of Stocks to Buy

Guide: `docs/top_picks.md`, for an investor who only buys and holds ten or twenty stocks.

| Function (`factorlab.research`) | What it does | Reference |
| :--- | :--- | :--- |
| `buy_only_list(scores, returns, n=20, exit_share=0.5)` | A list that sells a stock only when its rank has become bad and lets everything else run; returns, weights and trades net of costs | **Novy-Marx & Velikov (2019, *FAJ*)** |
| `multi_horizon_scores(factors, returns, risk_model, horizons=(21, 63, 126))` | The average of walk-forward models trained on the hedged return over several horizons | **Blitz, Hanauer, Hoogteijling & Howard (2023, *JFDS*)** |
| `compare_picks(scores, returns, risk_model, n=(10, 20))` | Lists of several scores on random halves of the universe, against the average stock, stocks of the same beta and volatility, stocks of the same industry and styles, an index, and lists sorted on beta and volatility alone | **Daniel, Grinblatt, Titman & Wermers (1997, *JF*)** |

```python
score = multi_horizon_scores(factors, panel["ret"], risk_model, universe=panel["in_universe"])
picks = buy_only_list(score, panel["ret"], n=20, cost_bps=20, universe=panel["in_universe"])
picks.weights.iloc[-1], picks.trades.tail()
compare_picks({"usual": old_score, "long horizons": score}, panel["ret"], risk_model, universe=panel["in_universe"]).table
```

On the point-in-time S&P 500 from 2016 to December 2026 (standard errors in brackets), the solid result is to sell late: keeping a stock until it leaves the better half of the ranking is worth 4% to 7% a year against a monthly renewal when a trade costs 0.5% (1.3% to 2.2%), nearly all of it saved costs. The average of three horizons earned 5.2% (3.4%) and 4.7% (3.2%) a year above the average member with 10 and 20 stocks at 0.2% a trade, 3.9% (2.3%) and 4.3% (2.0%) more than the usual model trained on return ranks one month ahead. Most of that is other industries and styles: against stocks with the same exposures the difference is 0.9% (1.9%) and 1.1% (1.3%). It is no proof of stock picking, and a list sorted on beta alone did better in these years because of a few semiconductor companies. The guide has the other labels, boosted trees, the selling limits and 195 Ken French portfolios.

---

### 5.20 A Short List of Top Picks: When to Replace a Pick, How Many, and the Odds

Guide: `docs/replacing_top_picks.md`, with the formula, its derivation in words, the results on real returns with a planted skill, and the limits.

| Tool | What it does | Reference |
| :--- | :--- | :--- |
| `replacement_band(n_names, n_assets, round_trip_cost, payoff, half_life, look_every=...)` | How much more a year another stock has to promise before a pick is replaced, how far a pick may fall, what the list earns before and after costs, and a limit that no rule on the same scores can beat. Exact for scores that fade exponentially, with a correction for lists that are looked at only once in a while. | **Whittle (1988)**; **Dixit (1989, *JPE*)**; **Chernoff & Petkau (1986)** |
| `plan_top_picks(...)` | By number of names, for an account of a given size and a fee per order: return, costs, tracking error, orders a year, the information coefficient at which the list only breaks even, the odds of being ahead after 1, 3 and 5 years. | **Ding & Martin (2017, *JEF*)** |
| `TopPicksOptimizer` | The long-only list built with that rule: equal places, weights left to drift, risk measured against a benchmark, costs by stock or market, limits per group in one or several groupings. A missing score or a closed exchange is no reason to trade: the last score counts, faded, and `BacktestEngine` tells it which picks cannot be traded (`hold_fixed`). | |
| `factorlab.portfolio.account.SwitchRule` | The rule for an account in whole shares at a broker with fixed fees: the gain that a switch has to bring, by what the share to buy costs (`--account fineco --hurdle auto`, [docs/private_account.md](docs/private_account.md)). | |
| `factorlab.research.PlantedSignals`, `skill_kept` | Scores with a known information coefficient on real returns, and the same noise without skill, so that two portfolio rules can be told apart where a backtest of a real signal cannot; paired differences with errors over the draws and over time. | |

```python
from factorlab.portfolio.optimization import TopPicksOptimizer, ic_per_bar, plan_top_picks

plan_top_picks(n_assets=800, ic=0.02, half_life=90, volatility=0.28, capital=25_000, order_fee=3.4, cost_rate=0.002,
               ic_volatility=0.03, ic_error=0.01, common_tracking_error=0.055)
optimizer = TopPicksOptimizer(n_names=10, half_life=63, ic=ic_per_bar(0.02, 21, 63), round_trip_cost=cost_by_stock, look_every=5,
                              risk_model=model, benchmark=benchmark, groups=sectors, max_group_weight=0.30)
weights = optimizer.fit(returns).transform(scores, current_weights)
optimizer.diagnostics_["swaps"]          # what was sold and bought, the gain a year and the hurdle it had to pass
```

With an information coefficient of 0.02 planted into the returns of the S&P 500 from 2016 to 2026 and the fees of an account of 25,000, ten names picked by this rule grow by 14.5% a year after costs of 1.7%, and by 6.4% after costs of 11.2% when any better stock replaces a pick; without skill the list grows by 9.6%, and the index grew by 14.2%. In simulation the rule earns 90% to 99% of what the limit allows. The scores of that test know the future: it compares rules and says nothing about the skill of a real signal.

Section 5.19 asks the same question from the other side: there a stock is sold at a fixed rank, tested on real forecasts; here the limit follows from the cost of a trade and from how fast the forecasts fade, tested on forecasts of known skill. The answers agree: sell late, and later the dearer a trade is.

### 5.21 The Winner of Many Trials, Rebalance Timing Luck & Whole Shares

Guide: `docs/winner_timing_whole_shares.md`, with the method of each, what it shows on the point-in-time S&P 500, the limits and what was checked against the papers.

| Module | What it adds | Reference |
| :--- | :--- | :--- |
| `factorlab.research.selection_inference` | `winner_inference(estimates, covariance)`: an estimate and a confidence interval for the one trial that was picked as the best of many. The conditional version is exact given that this trial won; the hybrid bounds it by the interval valid for all trials at once and is the one to report. `p_value` given the winner, `margin_se` (how far the winner is from losing, in its standard errors) and the rival that sets it. `sharpe_winner_inference(returns_matrix)` does it for Sharpe ratios with a covariance that allows for fat tails, correlation between trials and serial correlation of the returns (`sharpe_vector_covariance`, Newey-West after an AR(1) filter). How far a rival's error moves with the winner's is decided rival by rival (`dependence="auto"`): from same-period returns, which keeps near-copies of one strategy from pushing the corrected value upwards, and from the long-run covariance for the rivals where the lags demonstrably matter (trials that follow one another with a delay, or that differ in serial correlation). A trial that never traded is left out of the race (`idle`). `TrialRegistry.winner_inference()` for the logged trials, with a warning when one short trial decides the sample. | **Andrews, Kitagawa & McCloskey (2024, *QJE*)**; **Lee, Sun, Sun & Taylor (2016, *AoS*)** |
| `factorlab.research.rebalance_timing` | `timing_luck(returns_by_offset)`: the same strategy on every calendar it could have been rebalanced on, per calendar and as an account split over all of them, the spread of return and Sharpe ratio against the Sharpe ratio's standard error, and what is left of it with 1, 3, 7 ... tranches. `timing_luck_sweep(run, period)` calls your backtest for every offset; `tranche_returns`, `rebalance_schedules`. | **Blitz, van der Grient & van Vliet (2010)**; **Hoffstein, Sibears & Faber (2019)** |
| `factorlab.portfolio.construction.whole_shares` | `whole_share_portfolio(target_weights, prices, capital, covariance=...)`: the whole shares a small account should hold. Share counts are chosen together, tracking variance against the target set against what the orders cost once (commission with its minimum, half the spread, a purchase tax), so that an order that does not pay its minimum commission is not sent and a position already held is kept when moving it is not worth an order. `OrderCosts`, lots, fractional shares, a cash buffer, a weight cap, substitutes; `round_to_whole_shares` gives the three usual rules for comparison. | **Kellerer, Mansini & Speranza (2000)**; **Bonami & Lejeune (2009, *OR*)** |

```python
from factorlab.research import sharpe_winner_inference, timing_luck_sweep
from factorlab.portfolio.construction import OrderCosts, whole_share_portfolio

out = sharpe_winner_inference(returns_matrix, ann_factor=252)               # dates x trials, every trial that competed
out[["winner", "estimate", "hybrid_estimate", "hybrid_low", "hybrid_high", "p_value", "margin_se"]]

luck = timing_luck_sweep(lambda offset: my_backtest(start=first_day + offset), period=21)
luck["by_offset"].loc["all offsets"], luck["by_tranches"], luck["luck"]

res = whole_share_portfolio(target_weights, prices, capital=2500.0, covariance=risk_model.covariance(date, names),
                            current_shares=held, costs=OrderCosts(min_fee=1.0, per_share=0.005, max_fee_rate=0.01),
                            risk_aversion=3.0, horizon=63.0)
res.orders, res.cash, res.cost, res.tracking_error, res.comparison
```

On the point-in-time S&P 500: the best of 120 catalogue factors net of costs (`rd_to_market`, Sharpe ratio 0.77, usual interval 0.21 to 1.33) is worth 0.63 once its selection is allowed for, with an interval from -0.33 to 1.32; before costs the first two factors are so close that the data say almost nothing about the winner. A 20-stock momentum portfolio rebalanced every 21 days earns 10.3% to 13.7% a year depending on the day of the month alone (7.5% to 15.6% when rebalanced every 63 days): little against the noise of one track record, and most of the noise in a comparison between two variants of one strategy. With a covariance matrix the whole-share portfolio of a 2,500-dollar account tracks a 20-stock target with an error of 5.0% a year instead of 11.8% for the usual rounding rule, and with a one-dollar minimum commission it pays 1.2% of the account a year instead of 5.5%.

### 5.22 Forecast Standard Errors, What a Complex Model Learned & the Promotion Ledger

Guides: `docs/forecast_uncertainty_complexity_audit.md` and `docs/promotion_ledger.md`.

| Module | What it adds | Reference |
| :--- | :--- | :--- |
| `factorlab.learning.forecast_uncertainty` | `panel_forecast_uncertainty(features, forward_returns, horizon=...)`: the standard error of every stock's expected-return forecast from a pooled regression, clustered by date (the stocks of one day share their surprises), with lags for targets that overlap and residuals from fits that leave each date out. `fit.table(latest)` (forecast, standard error, t), `fit.standard_errors` (the `alpha_se` of the optimizers), `fit.error_covariance`, `fit.portfolio_standard_error`. `uncertainty_averse_weights`: the portfolio that assumes the worst inside each forecast's interval, which holds a stock only when its expected return exceeds its own margin of error. `significant_forecasts`: the stocks whose forecast survives a false discovery rate. | **Liao, Ma, Neuhierl & Schilling (2025)**; **Driscoll & Kraay (1998, *REStat*)**; **MacKinnon, Nielsen & Webb (2023, *JoE*)**; **Benjamini & Yekutieli (2001, *AoS*)** |
| `factorlab.learning.complexity_audit` | What a ridge model with many features does with the past: `ridge_forecast_weights` and `rff_forecast_weights` (every forecast as a weighted sum of the training targets), `forecast_weight_profile` (weights by lag, on the stock's own past, observations that carry a forecast), `ridge_effective_parameters`, `rff_effective_parameters`, and `complexity_audit` for a random-feature market-timing model: its weights, its alpha against a one-line volatility-timed momentum rule, and the same model on returns with reversal planted in them. | **Nagel (2025)**; **Kelly, Malamud & Zhou (2024, *JF*)** |
| `factorlab.research.promotion` | `PromotionLedger`: when a rule followed on paper may start trading, for a research process that never ends. Each candidate is registered at birth with a frozen definition, a scale and a share of a lifetime budget; only returns after birth count; it is promoted when its betting evidence reaches `1 / (alpha * share)`. The chance of ever promoting any rule without an edge is at most `alpha`, however often the ledger is read and however the births react to what was seen. `years_to_promotion`, `promotion_odds`, `plan_budget` (how long a promotion takes and how to divide the budget), `decay_detector` (an alarm after promotion with a stated false-alarm rate), `shortlist()` (candidates worth a closer look at a false discovery rate). | **Benhamou, Ohana, Guez, Setrouk, Saadi & Jacquot (2026)**; **Shin, Ramdas & Rinaldo (2024, *NEJSDS*)**; **Wang & Ramdas (2022, *JRSS-B*)**; **Ville (1939)** |

```python
from factorlab.learning import panel_forecast_uncertainty, significant_forecasts, uncertainty_averse_weights, rff_effective_parameters
from factorlab.research import PromotionLedger, years_to_promotion

fit = panel_forecast_uncertainty(features, forward_returns, horizon=21, fill_value=0.0)      # rows (date, asset)
table = fit.table(features.loc[[today]])                                                   # forecast, forecast_se, t_stat
significant_forecasts(table["forecast"], table["forecast_se"], level=0.10, method="by")    # t, p, q, selected
weights = uncertainty_averse_weights(table["forecast"], table["forecast_se"], covariance * 21, risk_aversion=2.5,
                                     confidence=0.5, budget=1.0, long_only=True, max_weight=0.05)
rff_effective_parameters(model, train)                                                     # parameters the penalty leaves free

ledger = PromotionLedger(alpha=0.05, path="promotions.json")
ledger.register("momentum_v1", definition=spec, birth="2026-12-31", share=0.25, pre_birth_returns=backtest_returns)
ledger.record("momentum_v1", 0.0031, date="2027-01-04")                                    # every day the rule ran
ledger.status(), ledger.promoted(), ledger.shortlist()
years_to_promotion(sharpe=1.0, share=0.25)
```

On the point-in-time S&P 500: a pooled regression of 21-day returns on eight style characteristics that takes its 1.7 million rows as independent gives beta a t-statistic of 29; with the dependence within a day and the overlap allowed for, none of the eight reaches 2, and a split-sample check shows that the second set of standard errors is the right one (the first is too small by a factor of 10 to 23). On none of 129 monthly dates does a single stock's forecast pass a false discovery rate of 10%, and the portfolios built on those forecasts do no better than equal weights. The random-feature model of the daily example (128 features, `shrinkage=2.0`) has half an effective parameter: it is a smooth average, not a complex model, and adds nothing to a linear regression out of sample. Replayed over nine years of 120 catalogue factors with equal shares, the ledger promotes none, where a t-test read every day promotes 34, whose Sharpe ratio afterwards has a median of -0.05. The price is time: with a quarter of the budget a rule with a true annual Sharpe ratio of 2 is promoted after 2.9 years on average, one of 1 within ten years in 54% of cases, and one of 0.5 in 9%.

---

## 6. Quickstart Walkthroughs

### 6.1 Causal Factor, Orthogonalization & Triple-Barrier Pipeline (`yfinance`)

```python
import pandas as pd
import yfinance as yf
from factorlab.core import Pipeline
from factorlab.features.transforms import PctChange, Orthogonalize, ZScore
from factorlab.factors.library.trend import PriceMomentum
from factorlab.factors.library.volatility import YangZhang
from factorlab.factors.library.liquidity import EDGE
from factorlab.targets import ForwardReturns, TripleBarrierLabels

# Download daily OHLCV for 10 multi-sector US Large-Cap Equities into a (date, ticker) MultiIndex panel
tickers = ["AAPL", "MSFT", "NVDA", "JPM", "UNH", "AMZN", "PG", "CAT", "XOM", "GOOGL"]
raw = yf.download(tickers, start="2023-01-01", end="2026-12-01", auto_adjust=True, progress=False)
df = (
    raw[["Open", "High", "Low", "Close", "Volume"]]
    .rename(columns=str.lower)
    .stack(level=1, future_stack=True)
    .rename_axis(["date", "ticker"])
    .sort_index()
    .dropna()
)

# 1. Causal OHLC microstructure spread, daily Yang-Zhang volatility & 6M-1M momentum
df = PctChange(input_col="close", output_col="ret", lags=1).fit_transform(df)
df = EDGE(window_type="rolling", window_size=21, sign=False, output_col="edge_spread").compute(df)
df = YangZhang(window_type="rolling", window_size=21, annualize=False).compute(df)
df = PriceMomentum(input_col="close", window_size=126, skip_lags=21, scaling_window=126).compute(df)

# 2. Cross-sectional z-scoring & symmetric Lowdin orthogonalization
pipe = Pipeline([
    ("z_mom", ZScore(input_col="PriceMomentum_126", output_col="z_mom", axis="cs")),
    ("z_vol", ZScore(input_col="YangZhang_rolling_21", output_col="z_vol", axis="cs")),
    ("orth", Orthogonalize(input_cols=["z_mom", "z_vol"], axis="cs")),
])
df = pipe.fit_transform(df)

# 3. 21-day forward returns & Lopez de Prado volatility-scaled triple-barrier labels
df = ForwardReturns(input_col="close", horizon=21, ret_type="simple", output_col="fwd_21d").compute(df)
df = TripleBarrierLabels(
    price_col="close", vol_col="YangZhang_rolling_21", pt_mult=2.0, sl_mult=2.0, max_holding=10
).compute(df)
```

### 6.2 Event-Driven Portfolio Backtest with QIS Shrinkage, Composite Costs & Attribution

```python
from factorlab.signals import ScoreSignal
from factorlab.portfolio.optimization import MeanVarianceOptimizer
from factorlab.portfolio.cost_models import (
    FixedCommissionModel, SpreadCostModel, SquareRootImpactModel, FundingCostModel, CompositeCostModel,
)
from factorlab.strategy import Strategy
from factorlab.backtesting import BacktestEngine
from factorlab.analytics import Metrics

# Map orthogonalized momentum into [-1, 1] cross-sectional signal
sig_pipe = Pipeline([
    ("sig", ScoreSignal(input_col="z_mom_orth", output_col="signal", axis="cs", mapping="tanh")),
])

# Market-neutral Long-Short MVO using Ledoit-Wolf (2022) QIS covariance shrinkage & L1 turnover penalty
optimizer = MeanVarianceOptimizer(
    window_size=126,
    risk_estimator="qis_covariance",
    risk_aversion=10.0,
    ic=0.06,
    turnover_penalty=0.0005,
    min_weight=-0.15,
    max_weight=0.15,
    budget=1.0,
    dollar_neutral=True,
)

# Realistic execution + daily equity short-borrow cost model
spreads_w = df["edge_spread"].unstack("ticker").ffill().fillna(0.0004)
vols_w = df["YangZhang_rolling_21"].unstack("ticker").ffill().fillna(0.015)
adv_w = (df["close"] * df["volume"]).unstack("ticker").rolling(21, min_periods=5).mean().ffill().fillna(1e8)

cost_model = CompositeCostModel([
    FixedCommissionModel(rate=0.0002),
    SpreadCostModel(spreads=spreads_w, half_spread_factor=0.5),
    SquareRootImpactModel(volatilities=vols_w, adv=adv_w, impact_coeff=0.10),
    FundingCostModel(rates=0.0040 / 252.0, mode="short_borrow"),
])

bt_df = df.dropna(subset=["z_mom_orth"]).copy()
strategy = Strategy(
    name="MktNeutral_QIS_MVO",
    data_pipeline=sig_pipe,
    optimizer=optimizer,
    cost_model=cost_model,
    rebal_freq="month_end",
)

engine = BacktestEngine(config=strategy, data=bt_df, initial_capital=1_000_000.0, ann_factor=252, verbose=False)
results = engine.run_backtest()

metrics = Metrics(results["returns"], ret_type="simple", ann_factor=252)
print("Net Sharpe:", round(float(metrics.sharpe_ratio().iloc[0]), 3))
print("PSR(0):    ", round(float(metrics.probabilistic_sharpe_ratio(0.0).iloc[0]), 3))
```

---

## 7. Comprehensive End-to-End Showcases (`examples/`)

FactorLab includes two full-featured, production-tested CLI research & backtesting benchmarks under `examples/`:

### 7.1 Live Non-Crypto US Equities, Style/Macro ETFs & SEC Fundamentals (`yfinance`)

`examples/equities_etf_end_to_end_yfinance.py` exercises **every subsystem of FactorLab across 11 sequential stages** using real non-crypto market data downloaded live via `yfinance` (or a simulated market with `--offline`):

- **Universe:** 20 multi-sector S&P 500 US Large-Cap Equities (`AAPL, MSFT, NVDA, JPM, GS, BAC, UNH, JNJ, LLY, AMZN, HD, PG, KO, CAT, HON, XOM, CVX, GOOGL, META, NEE`), 7 traded US Style/Macro ETFs (`SPY, IWM, VLUE, MTUM, QUAL, USMV, TLT` constructing `MKT_RF, SMB, HML, MOM, BAB, QUAL, TERM`), 13-week US Treasury Bill yields (`^IRX`), corporate cash dividends, and `+60`-calendar-day SEC-filing-lagged point-in-time `mkt_cap`, `pit_book_equity`, `pit_earnings`, `pit_revenue` and `pit_total_assets`.
- **11 Stages Covered:**
  1. Live `yfinance` ingestion & `+60d` SEC point-in-time panel construction (with optional `.csv.gz` `--cache-dir`).
  2. `Pipeline` feature engineering, `LiquidityFilter`, `Weights(lags=1)`, and bit-identical `RollingTransform(R2PCA)` train $\to$ OOS verification.
  3. **40** alpha factors across all 9 non-crypto families (including `OvernightMomentum`, `InformationDiscreteness`, `High52Week`, `DownsideBeta`, `PastorStambaughLiquidity`, `RollSpread`, `Salience`, and `Coskewness`) + symmetric Löwdin cross-sectional `Orthogonalize` across 6 style sleeves (`Momentum`, `Value`, `Carry`, `Quality`, `Low-Risk`, `Reversal`).
  4. Multi-horizon targets, `TripleBarrierLabels`, Newey-West Bartlett HAC IC tear-sheets (`h=21`), 5-quintile & Fama-French `2x3` (`Size x Momentum`) conditional double sorts, and dollar-neutral `FMP` replication.
  5. Cross-sectional/time-series signals, horizon-purged `OptimalICFactorCombiner`, and Antonacci `DualSignal` blending.
  6. `PurgedKFold`, `CombinatorialPurgedCV`, **Kelly-Pruitt-Su (2019)** `IPCA`, **Kelly-Malamud-Zhou (2024)** `RandomFourierFeaturesRidge`, LARS `FeatureSelection`, ETF `granger_causality`, `PPCA`, walk-forward `Regression`, `SPCA` live tail forecasting, `Forecast`, `Classification`, and `strategy_param_grid_search`.
  7. **12** covariance estimators (`Sample`, `EWMA`, `SemiCov`, `LedoitWolf`, `OAS`, `NonlinearLW2020`, `MarchenkoPastur`, `MP_Detoned`, `QIS/LIS/GIS LW2022`, `Gerber_GS2`) benchmarked on OOS GMV volatility + `tail_dependence_matrix`, causal rolling `turbulence_index`, online `StatisticalJumpModel` SPY regimes, and a structural `FactorRiskModel` (market, sectors, countries and the style factors the universe can carry) with its scorecard and the predicted risk of the signal's long-short portfolio by factor.
  8. **15** `BacktestEngine` runs (`EqualWeighted`, `InverseVol`, `SignalWeighted`, `MinVol(QIS)`, `MinVol(Gerber)`, `RiskParity(ERC)`, `MaxDiversification`, `HRP`, `HERC(CVaR)`, `NCO(Denoised)`, `CVaR(Mean-95%)`, `CDaR(Mean-95%)`, `BlackLitterman(IC)`, `MVO(LongOnly-IC)`, `MVO(MktNeutral-LS)`) with `month_end` `Rebalancer` and `CompositeCostModel` (commission + dynamic `EDGE` spread + square-root impact + equity `short_borrow`).
  9. Full `Metrics` tear-sheet vs. `SPY` & `^IRX` (`PSR`, `DSR`, `MinTRL`, `CSCV PBO`, and **Romano-Wolf** stepdown FWER / **Harvey-Liu-Zhu** BHY FDR table), 5-factor `Performance.risk_return_attribution`, and `FactorModel.fama_macbeth_regression`.
  10. 20 PNG charts saved to `--output-dir`: wealth curves, monthly returns, IC bars, correlations, drawdowns, rolling Sharpe, return distribution, a one-page tear sheet, IC through time and by horizon, quintile returns, factor evidence, signal heatmap, weights history, risk contributions, clustered correlations, the market regime and the predicted risk of the long-short portfolio by factor.
  11. The signal report (`--report-dir`): evidence for every factor with a multiple-testing correction, today's ranking, the predicted risk of the long-short portfolio and its sources, and what changed since the previous run (section 5.14).

```bash
# Full run through today: 11 stages, 20 charts and the signal report
python3 examples/equities_etf_end_to_end_yfinance.py \
    --start 2022-06-01 \
    --eval-start 2024-01-02 \
    --output-dir ./factorlab_yf_charts \
    --report-dir ./factorlab_reports \
    --cache-dir ./factorlab_yf_cache

# Daily run (about half a minute): data, factors, signals and the report only
python3 examples/equities_etf_end_to_end_yfinance.py --daily --report-dir ./factorlab_reports

# No network: the same code on a simulated market (the report is marked as simulated)
python3 examples/equities_etf_end_to_end_yfinance.py --daily --offline
```

The data runs through today by default (`--end` sets another exclusive end date), and the cache refreshes once a day. The ticker list is a fixed set of survivors, which the run measures and states. `.github/workflows/daily-signals.yml` runs the daily mode on weekdays after each market's close and attaches the report to the run; `docs/daily_signal_report.md` explains how to read the report and how to schedule it.

**The factor risk model of Stage 7.** `run_factor_risk_model_stage` fits the `FactorRiskModel` of sections 5.7 and 7.5 on the example's own panel and reads the risk of the universe and of the signal's long-short portfolio off it. A factor return is estimated from one day's cross-section of stocks, so the universe decides how many factors the model gets, and the run prints what it chose and why:

- **Budget.** One free regression parameter per three stocks (`names_per_factor`). The market comes first, then the sectors and the countries that have five stocks (`min_group_names`), the others pooled as "Other sectors" and "Other countries" by `fold_thin_groups`; what is left goes to the styles in the order of `RISK_STYLE_PRIORITY`. A day's regression needs 2.5 stocks per parameter. The rule is the library's `size_factor_structure` (section 5.7), which the stage calls with the split date of its backtest: a style has to be known on that date and today, and its stability is measured on the history before it.
- **Styles.** A style is a candidate when it is known for four stocks in five and when its values a month apart correlate at least 0.80 across stocks (`style_stability`; the Barra USE4 notes call a factor below 0.80 too unstable to use). That rule leaves out the 21-day reversal, whose exposures turn over within the month.
- **What the two universes carry.** The 20 US stocks carry the market and five styles (beta, momentum, size, leverage, residual volatility); no sector has five stocks. The 50 EURO STOXX 50 members carry the market, three sectors and four countries of their own next to one pooled label each, and the styles that fit in the rest of the 16 free parameters (eight on the simulated market).
- **Output.** The factors with their predicted and realised volatility; the predicted risk of the equal-weighted universe, the cap-weighted universe and the long-short portfolio, split into market, sectors, countries, styles and stock-specific risk; the model's row in the covariance comparison; and, in the full run, the bias statistics of its one-day forecasts next to 252-day Ledoit-Wolf and sample covariances. Chart 20 and the signal report show the long-short portfolio's risk factor by factor.
- **Several exchanges.** In the Eurozone run a stock whose exchange is closed keeps its place in the model for three bars (`holiday_bars`, the model's `max_stale_bars`), so the forecast covers every stock on such a day.
- **Thin data.** Yahoo's four years of statements, a company without accounts, no capitalizations at all or a short history give a smaller model and a line that says why; fewer than six stocks give no model and a reason.

Measured with the stage's own code on real prices: the S&P 500 panel of section 7.5 cut down to the example's 20 stocks, and to the 50 largest index members of 1 June 2022 with the 12 Fama-French sectors (17 factors: market, six sectors, ten styles). The ranked signal is 12-1 momentum. The panel starts in June 2022 for the runs scored from 2024 and in January 2016 for those scored from 2018:

| One-day forecasts | 20 stocks, 2024 to Dec 2026 | 20 stocks, 2018 to Dec 2026 | 50 stocks, 2024 to Dec 2026 | 50 stocks, 2018 to Dec 2026 |
| :--- | ---: | ---: | ---: | ---: |
| Scored days | 740 | 2,249 | 740 | 2,249 |
| Bias statistic over six test portfolios: factor risk model | 0.937 to 1.011 | 0.988 to 1.069 | 0.935 to 1.087 | 0.998 to 1.069 |
| Ledoit-Wolf, 252 days | 1.051 to 1.163 | 1.038 to 1.270 | 1.075 to 1.297 | 1.040 to 1.401 |
| Sample covariance, 252 days | 1.068 to 1.198 | 1.062 to 1.302 | 1.084 to 1.387 | 1.059 to 1.500 |
| Mean QLIKE: factor risk model | 1.588 | 1.534 | 1.489 | 1.510 |
| Ledoit-Wolf, 252 days | 1.706 | 1.832 | 1.710 | 1.865 |
| Sample covariance, 252 days | 1.702 | 1.826 | 1.700 | 1.860 |
| Realised volatility of the minimum-variance portfolio rebuilt each day: factor risk model | 11.11% | 14.93% | 10.49% | 13.68% |
| Ledoit-Wolf, 252 days | 10.58% | 15.03% | 10.50% | 14.03% |
| Sample covariance, 252 days | 10.76% | 15.24% | 10.98% | 14.69% |

- **Calibration.** The factor model is within 9% of calibrated on every test portfolio in the four runs: 0.94 to 1.00 on the equal-weighted, random long-only and minimum-variance portfolios, 1.01 to 1.07 on the capitalization-weighted one. The rolling covariances under-predict on every portfolio, by 4% to 50%, most on the minimum-variance portfolio built on them. The mean QLIKE is lower for the factor model in every run.
- **The minimum-variance portfolio is no clear win with so few stocks.** The factor model's realised a lower volatility than the Ledoit-Wolf covariance's in three of the four runs, by 0.01 to 0.35 points, and a higher one with 20 stocks since 2024 (11.11% against 10.58%). With 252 days for 20 or 50 stocks a rolling covariance has enough observations for that job; a clear lead needs hundreds of stocks (12.0% against 12.9% on the S&P 500, section 7.5). In this example the factor model earns its place through calibrated forecasts and through the split of a portfolio's risk into factors.
- **The market factor's forecast.** These are the figures of the default model, whose market factor has its GARCH forecast once the panel holds 252 of its returns (section 5.7, which has the paired tests on these four runs). With `market_vol=None`, the default until December 2026, the mean QLIKE was 1.644, 1.632, 1.549 and 1.626, the minimum-variance portfolio realised 11.38%, 15.13%, 10.85% and 13.75%, and the bias statistics ran from 0.91 to 1.07 with the long-only and minimum-variance portfolios at 0.91 to 0.99.
- **Limits of this check.** The 20 stocks are survivors chosen today, and the 50 were chosen on 1 June 2022, which looks ahead for the window that starts in 2016. The prices and filings are those of the S&P 500 panel, not the example's own Yahoo download; the Eurozone run was checked on the simulated market only.

**Eurozone.** `--market eurozone`, or the entry script `examples/equities_etf_end_to_end_eurozone.py`, runs the same eleven stages on the 50 EURO STOXX 50 members in euro (guide: `docs/eurozone_example.md`):

```bash
python3 examples/equities_etf_end_to_end_eurozone.py --output-dir ./factorlab_eurozone_charts   # full run
python3 examples/equities_etf_end_to_end_eurozone.py --daily                                    # report in ./factorlab_reports_eurozone
python3 examples/equities_etf_end_to_end_eurozone.py --daily --offline                          # simulated market, no network
```

- **Data:** Yahoo prices on seven home exchanges, the iShares EURO STOXX 50 fund as benchmark, nine euro-denominated funds behind the same seven style factors, and the euro short-term rate from the ECB Data Portal (negative until July 2022 and kept negative; the return of an overnight-rate fund when the ECB cannot be reached).
- **Calendar:** a day counts when at least 75% of the stocks traded. A stock whose exchange was closed has no bar that day and keeps its latest scores in the daily report, which names it.
- **Accounts:** Yahoo statements only, taken as public 120 days after a fiscal year and 90 days after an interim period; half-yearly reporters use annual figures; accounts stated in dollars (four companies) are converted at the day's exchange rate.
- **Costs:** the purchase taxes of France (0.4%), Italy (0.2%) and Spain (0.2%) on 23 of the 50 stocks, on top of commission, spread, impact and borrow.
- **Survivorship:** the stocks are the index members of 13 December 2026, applied to the whole history. On real prices the equal-weighted portfolio of these 50 names returned 20.7% a year from January 2024 to 11 December 2026 against 13.6% for the index fund; most of that gap is this bias, and every run says so. None of the 49 tested factors passed the multiple-testing check.
- The US run gives the same numbers as before the two markets shared the code.

### 7.2 Multi-Factor Digital-Asset Perpetuals & On-Chain Benchmark

`examples/crypto_multifactor_benchmark.py` runs an end-to-end digital-asset perpetual futures and on-chain factor benchmark (`CryptoC4FactorSuite`, `EDGE` spread costs, perpetual funding settlement, `NCO`/`HRP`/`MVO`, and `PBO`/`DSR` evaluation) on deterministic synthetic panels or local CSV panels:

```bash
# Run on deterministic 24-asset synthetic perpetuals + on-chain panel
python3 examples/crypto_multifactor_benchmark.py

# Run on bundled Binance spot/perpetual CSV datasets
python3 examples/crypto_multifactor_benchmark.py --data-dir tests/datasets/data
```

---

### 7.3 Survivorship-Aware Free Data Panel

`examples/free_equity_data_layer.py` builds a point-in-time S&P 500 panel from Wikipedia, Yahoo Finance, SEC EDGAR, FRED and the Ken French library, prints the survivorship audit, and derives a filing-dated book-to-market signal restricted to each day's index members.

```bash
export SEC_USER_AGENT="Your Name you@example.com"
python3 examples/free_equity_data_layer.py --start 2018-01-01 --max-names 60
```

### 7.4 Factor Risk Model Calibration & Benchmark-Relative Backtest

`examples/factor_risk_model_calibration.py` simulates a market whose true covariance is known (`simulate_factor_panel`: market, industry and style factors, larger specific risk for small stocks, fat tails, and a period in which volatility doubles). It scores the `FactorRiskModel` against rolling sample, Ledoit-Wolf and QIS covariances with `compare_risk_models`, then trades one signal against a cap-weighted benchmark with `ConstrainedMeanVarianceOptimizer` under a 4% tracking-error limit, once per risk forecast.

```bash
python3 examples/factor_risk_model_calibration.py                 # 760 days, 150 stocks, about 100 seconds
python3 examples/factor_risk_model_calibration.py 300 60 3 120    # n_dates n_assets seed window, about 20 seconds
```

Default run. The bias statistic is 1.00 for a calibrated forecast and above 1 when risk was under-predicted. Min-var is the minimum-variance portfolio, L/S the random long-short portfolios, and TE the tracking error of the backtest measured with the simulation's own covariance (limit 4%):

| Risk forecast | L/S bias, calm | L/S bias, shock | L/S bias, after | Min-var bias, calm | Min-var bias, shock | Min-var bias, after | True TE, calm | True TE, shock | True TE, after |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FactorRiskModel` | 1.01 | 1.15 | 0.79 | 0.98 | 1.43 | 0.95 | 4.1% | 4.8% | 3.2% |
| `FactorRiskModel(regime_half_life=10)` | 1.01 | 1.06 | 0.92 | 0.98 | 1.42 | 0.96 | 4.1% | 4.5% | 3.7% |
| `FactorRiskModel(market_vol=None)` | 1.01 | 1.15 | 0.79 | 0.97 | 1.15 | 0.75 | | | |
| Sample covariance, 504 days | 1.01 | 1.82 | 0.87 | 1.46 | 2.90 | 1.24 | | | |
| Ledoit-Wolf, 504 days | 1.01 | 1.80 | 0.86 | 1.38 | 2.67 | 1.15 | 4.1% | 7.6% | 3.6% |
| QIS shrinkage, 504 days | 1.00 | 1.81 | 0.86 | 1.28 | 2.48 | 1.10 | | | |

In a calm market every forecast is calibrated on random portfolios, and only the factor model is calibrated on the minimum-variance portfolio, the one an optimizer builds. Around the shock the factor model lags by weeks on the long-short portfolios (too low during, too high after) and the rolling windows hardly react; a shorter `regime_half_life` closes most of the gap in this stylized shock. The minimum-variance portfolio is fully invested, so it carries the market factor, whose variance is the GARCH forecast of section 5.7 and not the estimate that takes the regime adjustment. This market is that forecast's hard case: volatility is constant until the day it doubles, the estimates made before the shock find no clustering to react with, and the forecast follows the step later than the model with its own market variance (1.43 against 1.15) and leaves it sooner (0.95 against 0.75). On a simulated market that clusters as real ones do the same shock reads 1.25 against 1.19 over 12 seeds, and on real prices the forecast is the better one through both crashes of section 7.5. The simulated returns follow a factor structure with the factors the model is given, so the example checks the estimation, not whether those factors describe real stocks.

### 7.5 Factor Risk Model on Real S&P 500 Prices

`examples/factor_risk_model_real_prices.py` asks what section 7.4 cannot: is the model calibrated on real stocks, where the factors only approximate what drives returns? It builds the point-in-time S&P 500 since 2013 from free sources (members from Wikipedia's change log, prices from Yahoo Finance and, for delisted stocks, Tiingo, share counts, book equity, earnings and SIC codes from the SEC), fits the `FactorRiskModel` on 12 industries and the eight core characteristics of `style_characteristics`, and scores one-day-ahead forecasts on 2,752 dates from January 2016 to December 2026 with `evaluate_risk_model(periods=...)`. It then trades a plain composite signal weekly against the capitalization-weighted index with `ConstrainedMeanVarianceOptimizer` under a 3% tracking-error limit. Its last section runs the tests of the USE4 notes on the same forecasts: rolling bias statistics, portfolios optimized on random alphas, every factor, specific risk by decile and predicted betas. The scorecard, the test of the market factor and the test of the betas also score the model without the market factor's GARCH forecast (`market_vol=None`); the forecast is the default since the run of 18 December 2026 (section 5.7). Two more sections run on request: the parameter values of USE4 against the defaults (`--parameters`) and the forecasts for stocks with a short history (`--short-histories`).

```bash
python3 examples/factor_risk_model_real_prices.py              # about 30 minutes the first time, 15 with a warm cache
python3 examples/factor_risk_model_real_prices.py --offline    # the same code on a simulated market, 1 minute
python3 examples/factor_risk_model_real_prices.py --industries ff49 --styles wide   # finer industries, eighteen styles
python3 examples/factor_risk_model_real_prices.py --horizon 21 --skip-backtest      # one-month forecasts, windows of 12 as in the USE4 notes
python3 examples/factor_risk_model_real_prices.py --parameters --skip-backtest --skip-use4   # section 5: the parameter values of USE4 against the defaults
python3 examples/factor_risk_model_real_prices.py --short-histories --skip-backtest --skip-use4   # section 6: every stock listed late, about 8 minutes more
python3 examples/factor_risk_model_real_prices.py --new-factors --styles wide --placebo-draws 11 --skip-backtest --skip-use4   # section 7: account styles, macro sensitivities and placebos (FRED_API_KEY)
```

`--industries ff17`, `ff30`, `ff38`, `ff48` or `ff49` replaces the 12 sectors by a finer Fama-French scheme and folds the industries with fewer than `--min-names` stocks (10) into the rest of their sector with `fold_thin_groups`; `--styles wide` gives the model every style of the library instead of the first eight: eighteen since the three read from the accounts joined in December 2026, fifteen in the runs recorded here before that (a panel cached before a style existed needs `--refresh` once). The backtest's industry limits stay on the 12 sectors. The tables below are the default run, 12 sectors and eight styles; what the two options change on the same panel is measured in section 5.7 (with both, an industry bet inside its sector moves from a bias of 1.35 to 1.03 and a tilt on leverage from 1.54 to 1.08).

Bias statistic by period, about 490 stocks per date (run of 18 December 2026, with the two defaults of that month: the market factor's GARCH forecast and the structural specific risk for short histories; the rows `market_vol=None` are the model without that forecast). 1.00 is calibrated; above 1 the risk was under-predicted:

| Test portfolio | Risk forecast | All | 2016-Feb 2020 | Covid crash | May 2020-2021 | 2022 | 2023-Mar 2025 | Tariff shock | Jun 2025 on |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cap-weighted index | default, at every `regime_half_life` | 1.03 | 0.98 | 1.42 | 1.05 | 1.16 | 0.99 | 1.34 | 1.00 |
|  | `market_vol=None` | 0.96 | 0.95 | 2.04 | 0.71 | 1.14 | 0.89 | 1.68 | 0.83 |
|  | Ledoit-Wolf, 504 days | 1.09 | 1.06 | 3.64 | 0.61 | 1.31 | 0.78 | 2.65 | 0.81 |
|  | QIS shrinkage, 504 days | 1.09 | 1.06 | 3.59 | 0.60 | 1.32 | 0.79 | 2.65 | 0.80 |
| Random long-short | `regime_half_life=42` | 1.06 | 1.08 | 1.48 | 0.94 | 1.04 | 1.06 | 0.99 | 1.06 |
|  | `regime_half_life=21` (default) | 1.06 | 1.08 | 1.33 | 0.97 | 1.03 | 1.06 | 0.98 | 1.06 |
|  | `regime_half_life=10` | 1.06 | 1.09 | 1.20 | 0.99 | 1.03 | 1.06 | 0.99 | 1.07 |
|  | `market_vol=None` | 1.06 | 1.08 | 1.39 | 0.96 | 1.04 | 1.06 | 1.01 | 1.05 |
|  | Ledoit-Wolf, 504 days | 1.06 | 1.03 | 2.30 | 0.89 | 0.99 | 1.00 | 1.15 | 1.12 |
|  | QIS shrinkage, 504 days | 1.06 | 1.03 | 2.34 | 0.90 | 0.99 | 1.00 | 1.15 | 1.12 |
| Minimum variance | `regime_half_life=42` | 1.01 | 0.95 | 2.01 | 1.05 | 1.10 | 0.97 | 1.21 | 0.90 |
|  | `regime_half_life=21` (default) | 1.01 | 0.95 | 1.87 | 1.06 | 1.10 | 0.97 | 1.17 | 0.90 |
|  | `regime_half_life=10` | 1.00 | 0.95 | 1.74 | 1.06 | 1.10 | 0.97 | 1.14 | 0.89 |
|  | `market_vol=None` | 0.97 | 0.95 | 2.25 | 0.88 | 1.05 | 0.91 | 1.44 | 0.79 |
|  | Ledoit-Wolf, 504 days | 2.78 | 2.65 | 8.46 | 1.91 | 2.92 | 2.79 | 3.70 | 2.07 |
|  | QIS shrinkage, 504 days | 2.05 | 1.68 | 6.93 | 1.59 | 2.01 | 1.62 | 3.30 | 2.38 |

Backtest, weekly rebalancing, 571 rebalances, no limit relaxed:

| Realised tracking error (limit 3%) | All | 2016-Feb 2020 | Covid crash | May 2020-2021 | 2022 | 2023-Mar 2025 | Tariff shock | Jun 2025 on |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `regime_half_life=42` | 2.99% | 2.82% | 4.17% | 3.17% | 2.87% | 3.07% | 3.24% | 2.87% |
| `regime_half_life=21` (default) | 3.00% | 2.82% | 3.85% | 3.30% | 2.87% | 3.07% | 3.24% | 2.88% |
| `regime_half_life=10` | 3.00% | 2.82% | 3.30% | 3.32% | 2.90% | 3.09% | 3.36% | 2.90% |

- **Calm markets.** The factor model is calibrated on every test; its minimum-variance portfolio comes out at 0.95 in the calm years. The rolling covariances under-predict the risk of the portfolio optimized on them by a factor 1.6 to 2.9 in every calm period: 490 stocks and 504 days leave too few observations per parameter (the sample covariance is not shown; its figure is above 40 in every period). The factor model's minimum-variance portfolio realises a volatility of 12.0% a year; Ledoit-Wolf predicts 4.9% for its own and realises 12.9%. The root mean of the factor model's predicted variances is 11.2%, below the realised figure although the bias statistic is 1.01: the Covid crash carries a quarter of the squared returns of eleven years and half that share of the predicted variance, and the forecast no longer stays too high in the twenty months after it, which is what evened the pooled figure out with `market_vol=None` (12.7% predicted, 12.2% realised).
- **Crashes.** No forecast is calibrated through one. In the Covid crash the default model under-predicted the risk of the index 1.4 times, the model with its own market variance twice and the rolling windows 3.6 times; in the twenty months after it the index's realised risk was 5% above the default's forecast, 29% below that of the model with its own market variance and about 40% below the rolling windows'. A pooled figure near 1 can be the average of such errors (0.96 for the model with its own market variance), which is why the scorecard is read by period.
- **`regime_half_life`.** It moves the long-short and minimum-variance rows and no longer the index, whose forecast is the market factor's own. 21 or 10 days instead of 42 gives a lower or an equal QLIKE on one-day forecasts of long-short portfolios in every period but the tariff shock, where the three are within 0.012 (1.517, 1.521 and 1.529). In the backtest the Covid crash runs at 3.9% or 3.3% instead of 4.2% against the 3% limit, the twenty months after it at 3.3% instead of 3.2%, and the tariff shock at 3.2% to 3.4% at every setting. At a 21-day horizon (131 forecasts) 21 days and 42 are equal overall on long-short portfolios (QLIKE 1.396): 21 gains in the crash and costs 0.004 to 0.02 in calm periods, where 10 days costs 0.02 to 0.05. On this evidence 21 stays the setting for daily to weekly horizons; it is the library default since the run of 13 December 2026.
- **The backtest with and without the market factor's forecast** (both before the correction of the market values below). A portfolio held within a tracking-error limit of its benchmark has little market exposure, so the forecast changes it little: with `market_vol=None` the same three backtests realise 2.97%, 2.97% and 2.98% over the whole period against the same predicted 2.94%, and their daily active returns have a correlation of 0.99 with those of the run with the forecast. The small difference is in favour of the model's own variance. With the forecast the realised active variance is 1.0%, 1.4% and 1.3% higher (t 1.2, 2.2 and 2.5 on the paired daily squares), most of all in the tariff shock (3.24%, 3.25% and 3.37% against 3.09%, 3.12% and 3.27%); in the Covid crash the three read 4.03%, 3.61% and 3.14% against 4.25%, 3.57% and 3.16%. The likely reason is that the model's own market variance was the higher one on 69% of the days (index 0.96 against 1.03), which left the limit a small margin that a calibrated forecast does not leave.
- **What the adjustment cannot do.** It is one multiple for all factors, and the level of market volatility does not move with the level of the others. With the market factor's variance estimated like every other factor's and half-lives of 10 to 42 days, long-short portfolios, where the market cancels, came out at 1.21 to 1.55 in the crash and the index, which is almost only the market factor, at 1.75 to 2.23, and it stayed over-predicted afterwards whatever the half-life (run of 13 December 2026). That is why the market factor has a forecast of its own, which no `regime_half_life` moves; the two are compared at the end of this section.
- **Eigenfactor adjustment.** With three to fourteen years of history it moves only the minimum-variance rows. Measured on the model with its own market variance (runs of 13 and 14 December 2026), the figure at the default half-life is 1.01 without it and 0.97 with it over the whole test, 1.00 and 0.95 in the calm years, 2.30 and 2.22 in the Covid crash. The realised tracking error of the backtest is equal or up to 0.08 percentage points lower in every period and at every half-life. It earns its place while a model is young (section 5.7): in the first year of forecasts the same portfolio is under-predicted by about a fifth without it.
- **Survivorship.** Since 2016, 99.0% of the member-days of the index have a price (96.2% in 2016, 99.4% and more from 2020). 24 of the 221 companies that left the index have none at any free source: 20 takeovers or mergers and 4 dropped after their value collapsed (DO, ESV, FTR, MNK); 35 more lack part of their member days. The run prints these figures each time.
- **Market values corrected on 26 December 2026.** The panel had counted the spin-offs that Yahoo lists among the splits as share splits (`docs/free_data_layer.md`), so the capitalization of a member was wrong 87 times since 2013, for 47 trading days at the median, 63 of them within the test. It had also multiplied share counts filed after a split by that split a second time, which made BEN, UAA, HRL, TJX, MKC and SHW two or three times too large until their next report, for 643 member days in all. The first four sections of the example were repeated with both corrected and nothing else changed, and the tables above and in the next two blocks are from that run. No bias statistic of a test portfolio moves by more than 0.01, and the realised volatility of the minimum-variance portfolio stays at 12.0%. The realised tracking error rises by 0.1 to 0.2 points in the 50 days of the Covid crash, where the portfolios hold slightly different weights, and moves by at most 0.02 points in every other period. The blocks on the parameter values of USE4, on short histories and on new factors, and the one-month figures, are from the runs before the correction. The block on new factors was repeated with 12 sectors, one placebo draw and without the permutation test: no tilt bias moves by more than 0.01 (`investment_quality` with its group from 1.14 to 1.13), and the minimum-variance portfolio realises 6.2% less variance with the macro sensitivities instead of 6.0%.

**The tests of the USE4 notes on the same panel** (section 4 of the example, same run). One-day forecasts of the default model on the same 2,752 dates, bias statistics on rolling windows of 252 forecasts. A perfect forecast would show a mean absolute deviation from 1 (MRAD) of 0.036 if returns were normal and of 0.05 to 0.06 with the kurtosis of daily returns (`calibrated_bias(252, kurtosis=5)` to `9`):

| Test portfolio | Factor model: bias | MRAD | Lowest and highest window | Ledoit-Wolf, 504 days: bias | MRAD | Lowest and highest window |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cap-weighted index | 1.03 | 0.079 | 0.74 to 1.19 | 1.09 | 0.347 | 0.46 to 1.80 |
| Random long-short | 1.06 | 0.080 | 0.92 to 1.17 | 1.06 | 0.122 | 0.75 to 1.39 |
| Eigenfactors, lowest third | 1.09 | 0.093 | 1.00 to 1.20 |  |  |  |
| Optimized on random alphas | 1.02 | 0.065 | 0.89 to 1.15 | 2.16 | 1.118 | 1.29 to 2.61 |
| Minimum variance | 1.01 | 0.077 | 0.79 to 1.30 | 2.78 | 1.715 | 1.48 to 4.48 |

| Factors, each on its pure factor portfolio | Portfolios | Mean bias | MRAD | Lowest and highest window (group mean) |
| :--- | ---: | ---: | ---: | ---: |
| Market | 1 | 1.03 | 0.079 | 0.74 to 1.19 |
| Industries | 12 | 1.03 | 0.053 | 0.96 to 1.08 |
| Styles | 8 | 1.03 | 0.068 | 0.93 to 1.15 |
| Pairs of industries | 66 | 1.02 | 0.054 | 0.95 to 1.08 |

| Specific risk, decile of predicted specific volatility | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | All |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bias | 0.99 | 1.06 | 1.06 | 1.08 | 1.04 | 1.07 | 1.06 | 1.07 | 1.07 | 1.11 | 1.06 |
| Robust bias (median absolute standardized return) | 0.77 | 0.79 | 0.79 | 0.78 | 0.77 | 0.77 | 0.76 | 0.76 | 0.77 | 0.80 | 0.78 |

| Betas to the cap-weighted universe, 43 windows of 63 days | Slope | Slope, weighted by market variance | Rank correlation | Error | Error, weighted | Spread of predicted betas |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Factor model | 1.23 | 1.01 | 0.71 | 0.28 | 0.29 | 0.31 |
| Historical, 252 days | 0.97 | 0.79 | 0.73 | 0.27 | 0.31 | 0.40 |
| Historical, 504 days | 1.06 | 0.84 | 0.71 | 0.28 | 0.32 | 0.35 |

- **The index is the test the market factor's forecast had to pass.** With the model's own market variance the pooled 0.96 of the index hid the market factor: a quarter of its yearly windows lay in the band that holds nine in ten windows of a perfect forecast of normal returns (0.93 to 1.07) and under half in the wider band that fat tails give (0.88 to 1.13), and the statistic ran from 0.61 in the year to April 2021 to 1.27 in the year to January 2019, while the industries stayed between 0.95 and 1.08 and the styles between 0.92 and 1.16 as groups. With the GARCH forecast half of the market factor's windows lie in the first band and four fifths in the wider one. The lowest, 0.74, is the year to November 2017, in which the market's volatility was 7% against a long-run level of 12% in the estimates of that year, and the highest, 1.19, the year to January 2021, which holds the Covid crash. The two models are set side by side in the block below.
- **Hedged portfolios are forecast about as well as fat tails allow.** Long-short portfolios, pairs of industries and portfolios optimized on random alphas have an MRAD of 0.05 to 0.08, and the mean statistic of the optimized portfolios lies inside the first band in 93% of the windows and inside the wider one in 99%. On the Ledoit-Wolf covariance the optimized portfolios read 2.16: the optimizer finds the errors that random portfolios (1.06) do not show. The minimum-variance portfolio is fully invested and carries the market factor: its MRAD is 0.077, against 0.119 with the model's own market variance.
- **A bias of 1 can hide a volatility that is never right.** `reversal` reads 0.98 over the eleven years with yearly windows from 0.53 to 1.38 (MRAD 0.101), the widest of any factor. This suggests that its volatility moves faster than a half-life of 84 days follows, and it is consistent with the monthly reversal tilt that every variant of the model under-predicts (section 5.7).
- **One month ahead** (`--horizon 21`: 131 forecasts that do not overlap, windows of 12 as in the notes, where a perfect forecast has an MRAD of 0.17, or 0.20 with fat tails): index 0.95 (MRAD 0.24), long-short 1.05 (0.20), optimized 1.03 (0.20), minimum variance 1.04 (0.21). The styles read 1.07 on average, with book-to-price at 1.14 and reversal and liquidity at 1.11: a one-day covariance scaled to a month misses the serial correlation of the slow styles. The lags the notes use for it are in the model (`nw_lags`) and tested at the end of this section.
- **Specific risk is 6% too low on average and a fifth too high on an ordinary day.** The bias statistic is 1.06 (1.05 weighted by capitalization), close to that in deciles 2 to 9, 0.99 for the calmest tenth and 1.11 for the most volatile; by size it runs from 1.10 for the smallest tenth to about 1.05 for the largest three. The robust statistic reads 0.78 in every decile, and the kurtosis of the standardized specific returns is 38: the forecast is a variance, which the few days with company news dominate. For the 31 stocks scored with fewer than 60 returns behind them (spin-offs for the most part, 1,456 stock-days) the figure is 1.07 with the structural specific risk of section 5.7; with the rule of earlier versions it was 1.16, with 22 of the 31 above 1. This index has too few young stocks to judge a rule on them, so the last block of this section lists every stock late on purpose.
- **Predicted betas are right where the variance is, and too close together in a typical quarter.** In a typical window a stock the model puts at 1.3 realises about 1.37 (slope 1.23 on average, 1.28 in the 35 windows without one of the market's largest days), while the plain betas of the last 252 days are right (0.97). Weighted by the variance of the market in each window the order reverses: 1.01 for the model, 0.79 for the historical betas. The cause is in the returns. The betas of stocks move closer together on the days the market moves most: the beta factor's own sensitivity to the market factor is 0.36 on nine days in ten, 0.32 on the next 9% and 0.17 on the 28 days with the largest market moves, which carry 31% of the squared market returns of eleven years. A covariance weights days by their squared returns, so every estimate lands near 0.28 (the model's forecast averages 0.27), and switching off the eigenfactor adjustment, the sampling-error correction or the regime adjustment, or doubling the correlation half-life, moves the slope by less than 0.05. The two errors are close: 0.28 against 0.27 unweighted, 0.29 against 0.31 weighted. On this index the model's betas are no better than historical ones, unlike in **Sheikh (1996)**; a hedge sized on them is right for the days that drive its variance and slightly short of beta on the others.

**The market factor's forecast against the model's own variance** (section 5.7; same run). The default model's market factor has a variance of its own: a GARCH(1,1) forecast, estimated on the market factor's returns up to each date (156 estimates since January 2014), to which the factor covariance is scaled. The rows "model's own" are the model without it (`market_vol=None`, the default until that run), whose market factor has the exponentially weighted variance and the regime adjustment of every other factor. Same 2,752 dates, one-day forecasts:

| Test portfolio | Market factor's variance | All | 2016-Feb 2020 | Covid crash | May 2020-2021 | 2022 | 2023-Mar 2025 | Tariff shock | Jun 2025 on |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cap-weighted index, bias | model's own | 0.96 | 0.95 | 2.04 | 0.71 | 1.14 | 0.89 | 1.68 | 0.83 |
|  | GARCH (default) | 1.03 | 0.98 | 1.42 | 1.05 | 1.16 | 0.99 | 1.34 | 1.00 |
| Cap-weighted index, QLIKE | model's own | 1.80 | 1.90 | 3.75 | 1.72 | 1.36 | 1.59 | 3.61 | 1.79 |
|  | GARCH (default) | 1.62 | 1.74 | 1.56 | 1.44 | 1.43 | 1.57 | 2.66 | 1.59 |
| Minimum variance, bias | model's own | 0.97 | 0.95 | 2.25 | 0.88 | 1.05 | 0.91 | 1.44 | 0.79 |
|  | GARCH (default) | 1.01 | 0.95 | 1.87 | 1.06 | 1.10 | 0.97 | 1.17 | 0.90 |
| Minimum variance, QLIKE | model's own | 1.54 | 1.51 | 4.32 | 1.66 | 1.39 | 1.34 | 2.18 | 1.48 |
|  | GARCH (default) | 1.44 | 1.42 | 2.77 | 1.56 | 1.51 | 1.30 | 1.35 | 1.37 |
| Random long-short, bias | model's own | 1.06 | 1.08 | 1.39 | 0.96 | 1.04 | 1.06 | 1.01 | 1.05 |
|  | GARCH (default) | 1.06 | 1.08 | 1.33 | 0.97 | 1.03 | 1.06 | 0.98 | 1.06 |

| Rolling windows of 252 forecasts | Model's own: bias | MRAD | Lowest and highest window | Quarters between 0.8 and 1.2 | GARCH (default): bias | MRAD | Lowest and highest window | Quarters between 0.8 and 1.2 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Market factor, on its pure factor portfolio | 0.96 | 0.143 | 0.61 to 1.26 |  | 1.03 | 0.079 | 0.74 to 1.19 |  |
| Cap-weighted index | 0.96 | 0.144 | 0.61 to 1.27 | 20 of 44 | 1.03 | 0.079 | 0.74 to 1.19 | 36 of 44 |
| Minimum variance | 0.97 | 0.120 | 0.70 to 1.32 | 25 of 44 | 1.01 | 0.077 | 0.79 to 1.30 | 36 of 44 |
| Random long-short | 1.06 | 0.081 | 0.91 to 1.18 | 42 of 44 | 1.06 | 0.080 | 0.92 to 1.17 | 42 of 44 |
| Optimized on random alphas | 1.02 | 0.065 | 0.89 to 1.15 | 42 of 44 | 1.02 | 0.065 | 0.89 to 1.15 | 42 of 44 |
| Eigenfactors, lowest third | 1.09 | 0.093 | 1.00 to 1.20 |  | 1.09 | 0.093 | 1.00 to 1.20 |  |

- **The index passes the test of the yearly windows about as well as the hedged portfolios do.** Its MRAD falls from 0.144 to 0.079, next to 0.065 to 0.093 for the portfolios without market exposure and 0.05 to 0.06 for a perfect forecast of fat-tailed returns, and 36 of the 44 calendar quarters lie between 0.8 and 1.2 instead of 20. The two errors that the one multiplier could not avoid both shrink: the Covid crash from 2.04 to 1.42 and the twenty months after it from 0.71 to 1.05. The QLIKE is lower in six of the seven periods and by 0.18 overall, with a Diebold-Mariano t-statistic of -4.3 on the daily losses (Newey-West, 10 lags; -3.8 with 40). The exception is 2022, a year of slow decline in which both forecasts are about 15% too low and the faster one is the noisier (1.43 against 1.36, t +1.7).
- **Where the gain comes from.** The model's own market variance has a half-life of 84 days and a multiplier that it shares with twenty other factors, so it stays high for months after a shock: its median forecast of index volatility is 15.5% a year, the GARCH forecast's 12.6%, and the GARCH forecast is the lower one on 69% of the days. The estimated persistence rises with the history, from 0.75 in 2014 to 0.93 in 2019, and is 0.96 to 0.97 since 2021 (a half-life of about 20 days); the weight of the latest squared return is 0.14 to 0.23, and the long-run volatility 11% to 13% a year before the Covid crash and 17% after it. On the market factor alone a plain exponentially weighted variance with the best half-life, 10 days, has a QLIKE of 1.67 against 1.61 for GARCH and 1.79 for the model's own (t -2.7 for GARCH against the exponentially weighted variance).
- **The optimized side.** The minimum-variance portfolio is fully invested and carried the market factor's error: its bias moves from 0.97 to 1.01, its MRAD from 0.119 to 0.077 and its QLIKE from 1.54 to 1.43 (t -2.2 before the correction of the market values; the gain comes from the crashes and the months after them, and on the median day the two losses are equal), and its realised volatility from 12.2% to 12.0%. Portfolios optimized on random alphas and the least risky eigenfactors have no market exposure to speak of and do not move. Random long-short portfolios carry a little of it: their figures over the whole test stay (bias 1.06, MRAD 0.080 against 0.081), and the Covid crash reads 1.33 instead of 1.39 (QLIKE lower by 0.09 in the two stress periods, t 2.2, and by 0.004 overall, t 1.9). Predicted betas are unchanged: slope 1.23 against 1.22, 1.01 against 1.00 weighted by market variance, error 0.28 and 0.29. The style factor `beta`, whose sensitivity to the market factor the model puts at 0.27 on average, reads 1.06 instead of 1.03 with a lower QLIKE (1.44 against 1.46).
- **The scaling decides this.** Scaling the market factor's row and column instead, which keeps every correlation, gave the same figures for the index in the experiments behind this option, a worse minimum-variance portfolio (realised volatility 12.5%, bias 1.07) and betas that are too far apart where the variance is (slope weighted by market variance 0.91 instead of 1.00). With correlations kept, a market variance forecast below the model's own spreads the predicted betas of the stocks by the square root of the ratio; with sensitivities kept the betas stay where they were.
- **The asymmetric model is not worth its extra parameter here.** `market_vol="gjr"` puts almost all of the news term on negative returns (the plain weight falls to 0.03) and has a QLIKE of 1.60 for the index against 1.63 (t -1.2, not significant), with a worse calibration: bias 1.06, MRAD 0.092, highest window 1.33. Over a month it is level with the symmetric model (1.10 against 1.08).
- **One month ahead** (`--horizon 21`, 131 forecasts that do not overlap; the GARCH forecast is made for the 21 days). The index reads 0.95 instead of 0.91 with a QLIKE of 1.08 instead of 1.16 (t -1.8 on 131 forecasts) and the same MRAD, 0.24, against 0.17 to 0.20 for a perfect forecast. The minimum-variance portfolio shows no difference (bias 1.04 and 1.05, MRAD 0.21 both; its QLIKE of 1.66 against 1.57 is made by two months in which the portfolio's return is almost exactly zero, a value this loss cannot score: without them the difference is -0.08). 131 squared monthly returns settle little, so the market factor was also scored every day against the realised variance of its next 21 days: QLIKE 0.62 for the model's own variance, 0.53 for tomorrow's GARCH forecast held for the month and 0.46 for the forecast made for the horizon (t -2.4 against the model's own, -2.2 against the held forecast).
- **A short history is enough to start.** On the same panel cut to start in 2018, with the first GARCH estimate a year later and 1,744 forecasts from January 2020, the index's MRAD falls from 0.149 to 0.058 and its QLIKE from 1.74 to 1.53, and the Covid crash reads 1.38 instead of 2.03. The one-month forecasts of such a short history are too high after the crash (section 5.7).
- **What this does not show.** One index, eleven years, two crashes. The comparison with exponentially weighted variances and with multipliers was made on this panel, so the choice of GARCH is in sample even though every forecast is out of sample. On a simulated market without volatility clustering whose volatilities all double overnight, the forecast follows the step later than the model's own variance (sections 5.7 and 7.4). The forecast became the default with the run of 18 December 2026, once the settings of the USE4 notes (correlation half-life, Newey-West lags, the one-month horizon) had been tested on the same panel, so that the documented figures of the default model changed once. That test follows.

**The parameter values of USE4, one day and one month ahead** (`--parameters`, section 5 of the example). The notes give USE4 five Newey-West lags on factor volatilities, two on factor correlations and five on specific volatilities, a correlation half-life of 504 days, and regime half-lives of 42 days (USE4S) and 168 (USE4L, whose volatility half-lives are 252 days); section 5.7 lists them next to the library's values. Each row below is a set of changes to the library's defaults, which since the run of 18 December 2026 include the market factor's GARCH forecast: the first set takes that forecast away, the sets of the notes keep it. Each is scored on the same 2,752 dates and the same portfolios as the defaults: for one day, and for 21 days from every date (2,732 overlapping forecasts, with the GARCH forecast made for the 21 days). A cell is the QLIKE of the set less that of the defaults with the t-statistic of the difference in brackets (`compare_risk_models(baseline=...)`, section 5.7), negative being better; for the minimum-variance portfolio it is the realised variance of the set's own portfolio against that of the defaults' portfolio. The first row gives the levels.

| Change from the defaults | Index, 1 day | Long-short, 1 day | Optimized, 1 day | Min-variance variance, 1 day | Index, 21 days | Long-short, 21 days | Optimized, 21 days | Min-variance variance, 21 days |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| None (QLIKE; realised volatility) | 1.626 | 1.417 | 1.421 | 11.98% | 1.290 | 1.414 | 1.398 | 13.31% |
| Own market variance (`market_vol=None`) | +0.182 (+4.4) | +0.004 (+1.9) | +0.000 (+1.0) | +3.3% (+0.9) | +0.108 (+2.8) | +0.002 (+2.2) | -0.000 (-2.0) | +2.6% (+1.0) |
| Correlation half-life 504 | -0.000 (-2.8) | +0.000 (+1.3) | +0.001 (+0.8) | -1.3% (-0.6) | +0.000 (+0.3) | +0.000 (+0.8) | -0.000 (-0.5) | -1.8% (-0.9) |
| Lags 5 and 2 on the factors | +0.016 (+2.0) | +0.000 (+0.1) | +0.002 (+1.7) | +5.6% (+1.8) | +0.012 (+0.4) | +0.002 (+1.2) | -0.002 (-1.4) | -6.2% (-1.0) |
| Own market variance and those lags | +0.136 (+3.5) | +0.004 (+3.4) | +0.002 (+2.1) | +7.9% (+1.2) | +0.091 (+2.4) | +0.004 (+2.0) | -0.001 (-1.1) | -3.4% (-0.6) |
| Lags 5 on specific risk (half-life 252) | -0.000 (-0.9) | +0.000 (+1.0) | +0.005 (+2.0) | -0.7% (-0.7) | +0.000 (+1.7) | +0.000 (+0.5) | +0.002 (+0.6) | -0.4% (-0.4) |
| USE4S | +0.014 (+1.9) | +0.011 (+4.4) | +0.019 (+2.8) | +4.1% (+1.0) | +0.012 (+0.4) | +0.002 (+0.4) | -0.002 (-0.3) | -6.8% (-1.0) |
| USE4L | +0.020 (+2.9) | +0.039 (+3.4) | +0.048 (+2.0) | +4.7% (+2.0) | +0.010 (+0.4) | -0.007 (-0.8) | -0.020 (-2.3) | -7.5% (-1.0) |

- **There is little serial correlation to correct.** Over the scored days five Newey-West lags would put a multiple of 0.91 on the variance of the market factor, 1.02 on average on the 12 industries (0.92 to 1.14) and on the 8 styles (0.92 to 1.18), and 0.990 on the specific variances of all stocks together; the standard error for one factor is 0.05. Book-to-price (1.18), reversal (1.15) and two industries (1.14, 1.12) are the ones that trend.
- **The market factor's forecast is the one setting with a clear effect, at both horizons.** Without it the index is worse by 0.18 at one day (t 4.4) and by 0.11 over a month (t 2.8), on calm dates (t 4.3 and 2.9) and in the two stress periods (t 2.6 and 3.1); its bias statistic reads 0.96 instead of 1.03 and 0.98 instead of 1.01, and the minimum-variance portfolio built from the model realises 3% more variance at both horizons, which is within chance. The 131 monthly forecasts of the block above could not settle the one-month case (t -1.8); the 2,732 overlapping ones do, with a variance that allows for the overlap. This comparison is what made the forecast the default.
- **The lags on the factors do part of the forecast's job, and cost a little beside it.** The market factor's returns revert from one day to the next, most of all in the months after a shock, so on the model with its own market variance five lags lower that variance, by 12% on average and by a quarter in the twenty months after the Covid crash, the period in which that model's forecast of the index stays far too high (0.71): the index's loss against the defaults falls from 0.182 to 0.136 at one day. The GARCH forecast already comes down after a shock. Beside it the lags make the index worse by 0.016 at one day (t 2.0) and push its bias statistic to 1.10, nothing else gains, and the minimum-variance portfolio realises 6% more variance at one day (t 1.8).
- **Lags on specific risk find nothing to correct** and add noise where an optimizer looks: the bias statistic of the optimized portfolios rises from 1.02 to 1.05 at one day and from 1.03 to 1.05 over a month.
- **The slower half-lives lose at one day.** USE4S is worse for long-short and optimized portfolios (t 4.4 and 2.8) and USE4L for everything (t 2.0 to 3.4); through the two stress periods long-short portfolios read 1.26 and 1.54 against 1.19 and optimized ones 1.38 and 1.74 against 1.23, since a regime adjustment with a half-life of 42 or 168 days follows a shock late. The index, whose market factor has its forecast in every set, reads 1.49 and 1.48 against 1.38 there, which is the work of the lags. A correlation half-life of 504 days alone changes no QLIKE by more than 0.003, in either direction.
- **Over a month no set of the notes is distinguishable from the defaults, and the signs lean towards USE4 for optimized portfolios.** The minimum-variance portfolios of the lagged and the slower models realise 6% to 8% less variance than the defaults' (t -1.0), and the optimized portfolios of USE4L have a lower QLIKE (t -2.3). The table of the example has 168 cells of this kind, so about eight beyond 2 are expected by chance alone, and this is one sample with two crashes. It is the direction theory predicts: the lags and the longer windows are built for a holding period of a month. With a monthly horizon and an optimizer they are the settings to test on one's own universe; for the one-day forecasts that the rest of this section scores, and as defaults, they are not.
- **The wider factor set says the same.** With 49 industries folded at 10 stocks and 15 styles (`--industries ff49 --styles wide`): without the market factor's forecast the index is worse by 0.188 (t 4.3) and by 0.117 (t 3.2) at the two horizons; the factor lags cost the index 0.017 at one day (t 2.0) and the minimum-variance portfolio 6.5% of variance (t 2.7); USE4S is worse by 0.011 for long-short portfolios at one day (t 4.7), and its minimum-variance portfolio realises 9.1% less variance over a month (t -1.1).
- **What follows for the settings.** The library's half-lives and its absence of lags stay, and the market factor's GARCH forecast is the default since the run of 18 December 2026: every forecast of a default model with a market factor and a year of returns changed with it, and the figures of this section were measured again.

**Stocks with a short history** (`--short-histories`, section 6 of the example; same run. The structural specific risk of section 5.7 is the other default of December 2026, and this block scores it against the rule it replaced). Since 2016 only 33 stocks have been in the index with less than a year of prices behind them. So every stock is listed late on purpose: it loses the start of its history up to a random date, its characteristics are computed again from what is left (`listed_late`), and the models are fitted on the shortened panel (`short_histories`). Each of the 697 stocks with three years of rows is listed late four times, a fifth of them in each of 20 runs, which gives 2,000 listings with a scored forecast. A cell is the bias statistic, then the QLIKE less that of the old rule with the t-statistic of the difference (by date, Newey-West; negative is better):

| Returns the stock has had | 0 to 4 | 5 to 19 | 20 to 59 | 60 to 119 | 120 to 251 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Stock-days | 8,639 | 26,042 | 70,574 | 108,358 | 251,330 |
| **Specific risk.** Median of the size decile (`specific_structural=False`) | 1.23 | 1.13 | 1.12 | 1.09 | 1.03 |
| Structural (default) | 1.03, -0.127 (-3.7) | 0.99, -0.049 (-3.9) | 1.05, -0.042 (-6.0) | 1.06, -0.020 (-4.3) | 1.03, -0.001 (-6.7) |
| **Total risk.** Median of the size decile | 1.13 | 1.07 | 1.07 | 1.04 | 1.01 |
| Structural (default) | 1.01, -0.055 (-3.4) | 0.99, -0.025 (-3.9) | 1.03, -0.020 (-6.2) | 1.03, -0.005 (-3.5) | 1.01, -0.001 (-6.5) |
| Structural with fitted exposures (`missing_exposures="fit"`) | 1.02, -0.065 (-3.7) | 1.00, -0.031 (-4.3) | 1.04, -0.022 (-7.0) | 1.04, -0.011 (-3.9) | 1.02, -0.002 (-2.8) |
| **Squared specific returns** over those of the same stock-days with the whole history. Neutral exposures | 1.29 | 1.26 | 1.18 | 1.16 | 1.02 |
| Fitted exposures | 1.20 | 1.18 | 1.12 | 1.12 | 1.02 |

| The 33 stocks that really were young, on the complete panel | 0 to 4 | 5 to 19 | 20 to 59 | 60 to 119 | 120 to 251 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Stock-days | 73 | 395 | 1,094 | 1,525 | 2,912 |
| **Specific risk.** Median of the size decile | 2.77 | 1.49 | 0.95 | 0.92 | 1.15 |
| Structural (default) | 2.22, -2.344 (-2.1) | 1.30, -0.249 (-3.7) | 0.92, -0.011 (-1.0) | 0.95, +0.002 (+0.2) | 1.14, -0.008 (-0.9) |
| **Total risk.** Median of the size decile | 2.41 | 1.37 | 0.95 | 0.97 | 1.08 |
| Structural (default) | 2.03, -1.408 (-2.2) | 1.23, -0.170 (-3.1) | 0.93, +0.001 (+0.1) | 0.99, +0.006 (+1.0) | 1.08, -0.002 (-0.6) |
| Structural with fitted exposures | 2.02, -1.442 (-2.2) | 1.24, -0.157 (-2.9) | 0.94, +0.006 (+0.8) | 0.99, +0.013 (+1.8) | 1.08, -0.008 (-0.7) |

- **A stock the model had hardly seen was given too little risk.** With the typical variance of its size decile as the stand-in, its specific volatility was under-predicted by a fifth in its first five returns and by a tenth for the rest of its first quarter, and its total risk by 7% to 13%.
- **Two causes of about the same size.** The median of a size decile is a low stand-in, because specific variances are skewed to the right: scored against the median forecast of their size decile, the stocks with a year of returns read 1.16 where their own forecasts give 1.06, a tenth more. And a stock without a beta, a residual volatility, a momentum and a reversal is given the neutral exposure to each, so what those factors do to it stays in its specific returns: squared, they are 1.29 times those of the same stock on the same days with its whole history, and still 1.16 times after 60 returns, when the stock has some of its exposures and the old rule had stopped blending. A tenth, times the square root of 1.29, is the 1.23 of the first column to within its sampling error.
- **The structural specific risk closes it from the first day.** It reads 1.03 and 0.99 in the first twenty returns and at most 1.06 after, with a lower QLIKE at every length of history up to 120 returns (t -3.7 to -6.0), and total risk is within 3% of the realised one throughout. From 120 returns on the two rules give the same forecast (the difference of 0.001 is steady, hence its t-statistic, and too small to matter), and the stocks with a year of returns and more read 1.040 under both, with no difference in QLIKE (0.00000, t 0.0, on 1,365,098 stock-days of the complete panel): the regime adjustment is read from them alone, so nothing that is done for a young stock reaches them through it.
- **Fitted exposures are closer to the truth and not clearly better for risk.** Measured against the exposure the stock has with its whole history, the fitted value is at 0.50 of zero's mean squared distance for liquidity, 0.71 for beta, 0.73 for residual volatility, 0.74 for momentum and 0.85 for reversal, and it takes a third of the factor risk out of the specific returns (1.20 against 1.29). Against the default directly, total risk has a slightly lower QLIKE for the stocks listed late (-0.009, -0.005, -0.003 and -0.006 in the first four columns, t -2.0, -2.2, -1.3 and -3.1) and a slightly higher one for the 33 that really were young (+0.013, +0.005 and +0.007 between 5 and 120 returns, t 2.0, 1.5 and 1.8). The specific risk rows of the two cannot be compared by loss, since other exposures give other specific returns. The option exists; the default stays the neutral exposure.
- **Real new listings stay hard.** The 33 stocks are spin-offs and successors of mergers for the most part (CARR and OTIS, DOW and CTVA, GEHC and GEV among them), and 14 of them were in the index within their first five days. Their first five returns are under-predicted by a factor 2.2 instead of 2.8, and returns 5 to 19 by 1.30 instead of 1.49 (t -3.7); from the twentieth return on the rules do not differ. The first days of a spin-off are not what a cross-section of seasoned stocks describes, and 73 stock-days are no sample to fit a rule on.
- **The rest of this section hardly depends on the rule.** With the rule of earlier versions (`specific_structural=False`) sections 2 and 4 print the figures of the tables above but for three cells that differ by 0.01, eight statistics that differ by 0.001 (seven of them the lowest or the highest rolling window of a row), and the young stocks of the specific risk test: those with fewer than 60 returns read 1.16 instead of 1.07, those with 60 to 251 returns 1.01 instead of 1.02. The tracking errors of the backtests of section 3 are the same to the printed 0.01%.
- **What this does not show.** A stock listed late in the test is a seasoned company with its history hidden, which a new company is not, and this index takes in spin-offs, not IPOs. The first column moves from draw to draw (the old rule reads 1.11 in the first of the four draws and 1.23 over all), which is why four are pooled. The weight of a stock's own history was chosen on this panel.

**Factors the model does not have yet** (`--new-factors --styles wide --placebo-draws 11`, section 7 of the example; run of 25 December 2026 on the same panel with the library's defaults, about 20 minutes on four cores for the fifteen models). The model before has the fifteen styles that are not candidates. Each candidate is scored on its own tilt, the portfolio long the fifth of the stocks highest on it and short the lowest fifth, under the model before and under the model that adds its group; the sensitivities to three series of random numbers are the placebo, drawn eleven times. Section 5.7 has the tables for 12 sectors and for 49 industries folded at 10, the candidates that were left out and the limits.

| Candidate | Tilt bias before | With its group (QLIKE t) | Days with \|t\| above 2 |
| :--- | ---: | ---: | ---: |
| `earnings_quality` | 1.12 | 1.04 (-2.3) | 20% |
| `earnings_variability` | 1.12 | 1.06 (-3.5) | 17% |
| `investment_quality` | 1.25 | 1.14 (-6.6) | 14% |
| `rate_sensitivity` | 1.37 | 1.04 (-6.7) | 35% |
| `oil_sensitivity` | 1.36 | 1.03 (-4.6) | 28% |
| `dollar_sensitivity` | 1.35 | 1.05 (-6.8) | 28% |
| placebo, three series | 1.29 to 1.32 | 1.11 to 1.13 (-5.5 to -6.6) | 23% to 26% |

| Model | Random long-short, QLIKE t | Min-variance volatility | Its variance against before (t) |
| :--- | ---: | ---: | ---: |
| before, 15 styles | | 11.83% | |
| + account styles | -1.8 | 11.83% | -0.0% (-0.1) |
| + macro sensitivities | -6.1 | 11.47% | -6.0% (-2.1) |
| + both | -6.5 | 11.49% | -5.7% (-2.1) |
| + placebo, 11 draws | -0.4 to +2.7 | 11.59% to 11.87% | -4.1% to +0.6%, mean -1.9% (-1.5 to +0.2) |

- **The three account styles repair their own tilts and leave the rest alone.** They are in the default set of `style_characteristics` since this run.
- **A sort on any sensitivity estimated from returns finds risk the model lacks**, random numbers included (tilts 1.29 to 1.32), so the placebo is the yardstick. Rates, oil and the dollar pass it on their tilts (back to within 5%, and they take a third of the placebo tilts' excess where the placebo takes none of theirs) and on random long-short portfolios (t -6.1 against -0.4 to +2.7).
- **The minimum-variance portfolio realises 6.0% less variance with the macro sensitivities**, more than any of the 11 placebo draws here and of ten more with other random numbers (-4.5% to +2.0%), by a margin eleven years do not settle. The sensitivities are a function to call, not a default, and no example trades on them.

| Model | First component of the residuals | Shuffled copies | Excess (p) | By year: mean excess, windows refused at 5% |
| :--- | ---: | ---: | ---: | ---: |
| before, 15 styles | 1.82% | 1.36% | +33.8% (0.005) | +25.1%, 10 of 10 |
| + account styles | 1.76% | 1.31% | +33.9% (0.005) | +24.5%, 9 of 10 |
| + macro sensitivities | 1.36% | 1.19% | +15.0% (0.005) | +17.5%, 9 of 10 |
| + both | 1.34% | 1.17% | +14.9% (0.005) | +16.8%, 9 of 10 |
| + placebo, 11 draws | 1.54% to 1.66% | 1.21% to 1.27% | +27.6% to +32.8% (0.005 each) | +22.6% to +23.9%, 9 or 10 of 10 |

- **The specific returns are not independent under any of the models.** The table is the mosaic permutation test of section 5.7 (three groups of stocks, tiles of two days, 200 shuffled copies), an exact test of the claim a factor model makes about its residuals. Every model is refused with the lowest p-value 200 copies give, and in every year but 2020, when six of the fifteen models pass.
- **The macro sensitivities take away more than half of what the test sees** (excess 33.8% to 15.0%), a placebo a tenth (27.6% to 32.8% over eleven draws) and the account styles nothing. Unlike the gain of the minimum-variance portfolio, this one is in both halves of the sample.

### 7.6 Which Equity Factors Survive Costs and Multiple Testing

`examples/equity_factor_zoo_real_prices.py` runs the **132 catalogue factors** (including **36 novel FactorLab hypotheses**) and eight combinations of them (equal-weight composites, factor momentum, a walk-forward ridge, walk-forward trade-canceling `cost_aware_sdf_combination`, cost-aware `nonlinear_rff_sdf_combination`, walk-forward boosted trees, principal portfolios of industry momentum) through `evaluate_factor_zoo` on the point-in-time S&P 500 of section 7.5, extended with 45 fundamentals as known on each date and with the SEC filing columns. Top fifth minus bottom fifth, traded one bar after the signal, with a per-stock cost of 1 bp commission plus half a spread (median 2.7 bp one way) and a 30 bp borrow fee.

```bash
python3 examples/equity_factor_zoo_real_prices.py              # about 15 minutes of downloads the first time, then 28
python3 examples/equity_factor_zoo_real_prices.py --offline    # a simulated market with one planted effect, 1 minute
```

Benchmark run of 14 December 2026 on the initial 59-factor release (2,752 days from January 2016, 78 trials in the registry, about 36 effectively independent):

| Verdict | Candidates |
| :--- | ---: |
| holds (net return positive, q-value at most 10%, alpha against the styles) | 0 |
| significant alone, not after correction | 1 (`rd_to_market`: 9.3% a year net, Sharpe ratio 0.77, t 2.7) |
| positive, not significant | 19 |
| net return at or below zero | 45 |

The median candidate has a Sharpe ratio of -0.03 before costs and -0.11 after, and the best Sharpe ratio expected from this many trials without any skill is 0.64. Twelve-month momentum and book-to-price lose money before costs; one-week reversal earns 5.6% a year before costs and 2.7% after; none of the initial nine new factors in that run and none of the combinations comes close (the best, boosted trees, has a Sharpe ratio of 0.26; the expanded 132-factor catalogue adds 46 peer-reviewed SOTA factors and 27 new institutional flow, microstructure range-efficiency, liquidity-resilience, volatility-compression, liquidity-confirmed breakout, elastic inventory momentum, salience-filtered/panic-hedged/confirmed/crowding-adjusted momentum, peer overnight-intraday divergence, delayed-information drift, clientele-confirmed/cash-backed value, margin-stability moat, self-funded growth efficiency, post-earnings conviction drift, drawdown-recovery, low-volume-reversal, earnings-stability, supply-chain, cash-conversion, Cash-ROIC, self-funded R&D, balance-sheet-runway, and payout hypotheses documented in `docs/equity_factor_zoo.md`). The factor returns agree with Ken French's published factors (daily correlation 0.92 for momentum, 0.82 for value, 0.83 for reversal), and the same code finds a planted effect on a simulated market. Eleven years of the 500 most followed companies cannot show an effect with a Sharpe ratio of 0.5, so the result reads "not shown here", not "does not exist". The full 132-factor table, the periods and the checks are in `docs/equity_factor_zoo.md`.

Run of 23 December 2026 on the whole 132-factor catalogue with the 8 combinations (same prices and window, 140 trials, about 64 effectively independent, best Sharpe ratio expected without skill 0.71, 28 minutes and a peak of 9.8 GB of memory):

| Verdict | Candidates |
| :--- | ---: |
| holds (net return positive, q-value at most 10%, alpha against the styles) | 0 |
| significant alone, not after correction | 2 (`rd_to_market` as above; `overnight_intraday_vol_ratio`: 7.7% a year net, Sharpe ratio 0.65, t 2.3) |
| positive, not significant | 43 |
| net return at or below zero | 95 |

The median candidate has a Sharpe ratio of -0.01 before costs and -0.10 after. Of the 73 factors added after the first run, 24 have a positive net return and one of them is significant alone. The average rank of the 88 published factors earns 0.7% a year net (Sharpe ratio 0.06); `combo_cost_aware_sdf` and `combo_nonlinear_rff_sdf` lose 3.4% and 3.7% a year (ranks 103 and 107 of 140), below the ridge regression they extend (-1.7%); boosted trees go from a Sharpe ratio of 0.26 on 59 factors to 0.18 on 132. These figures are those of the last repeat of 26 December, made after the market values had been corrected for spin-offs and for share counts filed after a split (section 7.5). The two repeats of 25 December, after `trend_factor` was redefined and eight statement factors of change over a year were corrected, had 44 positive and 94 failing candidates; no factor holds in any of the five runs. The tables are in `docs/equity_factor_zoo.md`, section 4.

The five short selling factors need FINRA's data and have a test of their own, `examples/short_selling_factors_real_prices.py` (run of 26 December 2026, February 2018 to December 2026). None holds: `days_to_cover` earns 4.6% a year net (Sharpe ratio 0.46, p = 0.18 among the three short interest factors tried), and the trading volume in it earns as much without the short selling data; the other two lose money, and the daily volume factors have one year of history, too short to judge. Guide: `docs/short_selling_factors.md`.

Ten factors on information the catalogue never had have a test of their own as well, `examples/ownership_factors_real_prices.py` (26 December 2026; rules written down before any return): trades of insiders, holdings of investment managers, and the text of annual reports. None passes. `abnormal_fund_ownership`, what hedge-fund-like managers hold more of than they used to, comes closest: 3.2% a year net, Sharpe ratio 0.65, alpha t = 2.8, p = 0.07 against a pass mark of 0.04. On fund reports of 2000 to 2014 it lost 0.5% to 0.9% a year, so expect nothing from it. The same measure on all other managers earns nothing. The crowding of these managers does matter for risk (section 5.7, `fund_crowding`). Guide: `docs/ownership_factors.md`.

The S&P 500 is where mispricing should be rarest, so eleven rules for an investor who only buys were tested elsewhere (26 December 2026; rules written down before any return): eight on all US companies outside the S&P 500, dead ones included, two on published short positions in the Eurozone and one on country funds. None is worth acting on after costs; the best US rule earns 1.1% a year more than its group (t 1.0). The one lead from the S&P 500, `rd_to_market`, was taken to the JKP data and passes: 4.6% a year in the developed markets outside the United States since 1986 (t 3.6) and 3.1% since it was published (t 2.3), long-short, before costs, with no sign of it in the euro area since 2016. Of the 153 factors in that data, 54% had a t-statistic above 2 in the United States up to 2004 and 1% have one since 2016. Seven further tests (27 December 2026) buy where other holders sell whatever the price, or where an activist buys: spin-offs, stocks dropped from the largest 1,000 or from the STOXX Europe 600, companies in which an activist files, last year's losers at the end of December. None passes: spin-offs are 7.8% a year ahead of stocks of their size (t 1.0) and 0.9% behind without the best five. Guide: `docs/stock_picking_tests.md`.

### 7.7 Finer Industries & Country Factors on Simulated Markets

`examples/factor_risk_model_industries_countries.py` asks what a missing factor and what a thin factor cost, on two simulated markets where the factors behind the returns are known. The first has 400 stocks in 6 sectors split into 30 finer industries of 3 to 101 stocks, each with a factor of its own on top of its sector's; the second has 300 stocks in 6 industries and 5 countries of 26 to 132 stocks.

```bash
python3 examples/factor_risk_model_industries_countries.py               # 600 days, seed 1, about 45 seconds
python3 examples/factor_risk_model_industries_countries.py 300 240 3     # n_dates n_assets seed
```

| Model | Factors | Industry against its sector, 10 stocks or more | Fewer | Country against the market | Random long-short | Min-variance bias | Min-variance volatility |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 sectors | 10 | 1.14 | 1.03 | | 1.01 | 1.04 | 15.5% |
| 30 finer industries | 34 | 0.96 | 0.98 | | 1.00 | 1.02 | 15.9% |
| Finer industries, thin ones folded (`fold_thin_groups`) | 21 | 0.98 | 1.00 | | 1.00 | 1.05 | 15.7% |
| Industries only (second market) | 10 | | | 1.36 | 1.00 | 1.01 | 14.7% |
| Industries and countries (`country_col`) | 15 | | | 1.00 | 1.00 | 1.00 | 14.8% |

A model without the factor under-predicts the risk of the bet on it (an industry inside its sector by 12% to 18% on 16 seeds, a country against the market by 23% to 40% on 20), and random portfolios do not show it. Folding the 19 thin industries into the rest of their sector saves 13 factors at no cost in calibration. The price of more factors shows in the last column: the minimum-variance portfolio built on the 34 true factors is riskier than the one built on 10 in every one of 16 seeds, by 0.3 points on average, and folding gives back half of that. The real-price comparison is in section 5.7.

### 7.8 Daily Alpha Forecasting & Tax-/Cost-Aware Portfolio Construction (`US`, `US_50`, `S&P 500 PIT` & `Eurozone`)

`examples/daily_alpha_forecast_and_portfolio.py` ties the entire equity stack into a single end-to-end daily alpha forecasting, Euler risk attribution, walk-forward backtesting, and portfolio execution script for US (`--market us`, `--market us_50`, or `--universe sp500_pit`) and Eurozone (`--market eurozone`, 50 EURO STOXX 50 members across 7 exchanges) investing (also scheduled automatically via the `alpha-portfolio` job in `.github/workflows/daily-signals.yml`):

```bash
# Live US 50-stock 11-sector daily forecast & $100,000 benchmark-relative portfolio + order blotter
python3 examples/daily_alpha_forecast_and_portfolio.py --market us_50 --capital 100000

# Live Eurozone EURO STOXX 50 daily forecast, €250,000 FTT-aware portfolio & walk-forward backtest
python3 examples/daily_alpha_forecast_and_portfolio.py --market eurozone --capital 250000 --backtest

# Rebalance a personal small-capital Eurozone long-only account from holdings CSV (incl. CASH row)
python3 examples/daily_alpha_forecast_and_portfolio.py --market eurozone \
    --portfolio-mode long_only --holdings my_holdings.csv --max-names 15 --no-trade-band 0.005

# Follow a hypothetical long-only portfolio from day to day (orders filled at the next close, value vs the index fund)
python3 examples/daily_alpha_forecast_and_portfolio.py --market us_50 --portfolio-mode long_only \
    --capital 50000 --max-names 20 --paper --report-dir reports/us_paper

# Top picks for one private account in euro at FinecoBank: US and euro-area shares and ETFs in one ranking, every fee and tax
python3 examples/daily_alpha_forecast_and_portfolio.py --account fineco --holdings my_account.csv

# Offline deterministic smoke test (no network required)
python3 examples/daily_alpha_forecast_and_portfolio.py --market eurozone --offline
```

`--account fineco` ranks the S&P 500, the Nasdaq-100, the large euro-area companies and the UCITS ETFs on sectors, countries and the Nasdaq-100 in one list, by the return expected after fees, the currency spread, the tax on buying and the tax on dividends, and plans one long-only account in euro that holds the ten best (`--style core`: an account of index funds). The page shows where each expected return comes from (market, sector, the share's own signals, costs), what such lists earned in the past, and the orders. Two signals are followed on paper beside it, without any say in the picks, because only new months can show whether they work ([docs/signals_on_trial.md](docs/signals_on_trial.md)). The parts are in `factorlab.portfolio.account`: the bank's price lists with their minimum fees and currency spread, Italian taxes, a joint risk model in euro that looks through the funds, a whole-share optimizer that asks whether each order is worth its fees, and the same rules in the past. The page also divides what the real account, the paper account and the lists of the past have earned against the index funds into markets, currency, industries, styles, the choice of the shares, costs and taxes, and says what the holdings did in the past year when the US 10-year yield, the oil price or the dollar rose, with how far such a reading can be trusted ([docs/macro_reading.md](docs/macro_reading.md)). See [docs/private_account.md](docs/private_account.md).

The theme tilts `--jkp-prior` and `--openap-prior` are not in these commands. Both sources publish their whole history once a year, while the example counts a month as known 70 business days after it ends, so the history of the tilt uses months that were not public; the tilted blend is 0.99 correlated with the equal-weight one; and the JKP data is licensed for non-commercial use (CC BY-NC 4.0). The flags remain for research.

- **End-to-End Stages Executed per Run:** (1) live OHLCV/dividends/splits/FX (with automatic `TIINGO_API_KEY` / `MASSIVE_API_KEY` delisting-aware US price recovery via `--price-source`) + ECB €STR or `^IRX` + 35-field PIT accounting (`EdgarClient` + `sec_filing_panel` or `fetch_yahoo_pit_fundamentals` with IAS 21 FX translation) + optional US `FINNHUB_API_KEY` consensus EPS surprises, analyst consensus/revisions/dispersion/breadth & Form 4 insider MSPR (`--finnhub`); (2) full 132-factor `EQUITY_FACTORS` catalogue (+ active Finnhub PIT signals) with closed-exchange holiday carry; (3) wide Barra `style_characteristics` + `fold_thin_groups` + `FactorRiskModel` + online `StatisticalJumpModel` & `turbulence_index` regime risk scalar; (4) out-of-sample walk-forward combinations (`5d`, `21d`, `63d`) trained on strictly date-by-date causal macro-residual returns (**Paleologo 2025**) across equal-weight, factor momentum, trade-canceling `cost_aware_sdf_combination` (**Kozak, Nagel & Santosh 2020; DeMiguel et al. 2020; Ehsani & Linnainmaa 2022**), `nonlinear_rff_sdf_combination` (**Didisheim et al. 2024; Jensen et al. 2024**), Ridge, `HistGradientBoostingRegressor`, `horizon=23`-purged `IPCA` (**Kelly, Pruitt & Su 2019**), `horizon=23`-purged `RandomFourierFeaturesRidge` (**Kelly, Malamud & Zhou 2024**), `principal_portfolios` (**Kelly, Malamud & Pedersen 2023**), and optional causal `--jkp-prior` (**Jensen, Kelly & Pedersen 2023**) and `--openap-prior` (**Chen & Zimmermann 2022/2026**) theme tilts; (5) calibrated `%` active/total return forecasts via Empirical-Bayes shrunk OOS IC $\times$ stock specific volatility $\hat{\sigma}_{\text{spec},i}\sqrt{h}$, cross-model epistemic disagreement `alpha_se_1d_bps`, round-trip spread + FTT breakeven hurdles, and `evaluate_factor_zoo` multiple-testing scorecard; (6) side-by-side `ConstrainedMeanVarianceOptimizer` and `GarleanuPedersenOptimizer` portfolio construction (with Ceria & Stubbs 2006 / Boyd et al. 2024 net-zero ellipsoidal `alpha_uncertainty` SOCP regularization and causal Empirical-Bayes AR(1) `estimate_sleeve_decays`) across `benchmark_relative`, `long_only`, or `market_neutral` mandates with exact `FactorRiskModel.decompose` Euler asset & factor/specific variance attribution (`100.0%` sum) and Ledoit-Wolf `qis_covariance` cross-check; (7) whole-share or `--fractional` `BUY`/`SELL` order blotter (`latest_orders.csv`, `orders_<as_of>.md`) with `--max-names`, `--no-trade-band`, cross-source `REVIEW` tick sanity checks (Massive / Tiingo / Finnhub), and optional `--backtest` / `--cpcv` historical `BacktestEngine` + `PSR`/`DSR`/`MinTRL`/`CPCV` validation; and (8) self-contained `latest.html`, `latest_forecasts.csv`, `whats_new.md`, `latest.json`, and persistent `signal_state.json`.
- **Risk model sized to the universe.** Stage 3 gives the `FactorRiskModel` the factors its universe can carry (`size_factor_structure`, section 5.7): one free parameter per three stocks, spent on the market, then on the industries and Eurozone countries that have five stocks, then on the styles that are known and last a month. The 20 US stocks get the market and five styles (6 parameters; 13 until December 2026, which forecast worse on real prices for the long-only portfolios the run builds), `us_50` and the Eurozone about sixteen, and `sp500_pit` every industry and every style but the 21-day reversal. The run prints the choice: `[3]   Risk Model: market, 5 styles (6 free factors for 20 stocks)`.

---

## 8. Repository Structure & Test Suite

```text
factorlab/
├── examples/
│   ├── daily_alpha_forecast_and_portfolio.py # End-to-end daily alpha forecasting, FactorRiskModel, Euler risk, GP/Conic MVO, blotter & --backtest (US, US_50, S&P 500 PIT, Eurozone)
│   ├── equities_etf_end_to_end_yfinance.py   # 11-stage US Equities & Style ETF showcase (live yfinance or --offline), daily signal report, --market us|eurozone
│   ├── equities_etf_end_to_end_eurozone.py   # The same eleven stages on the EURO STOXX 50 members in euro (entry script)
│   ├── crypto_multifactor_benchmark.py       # Digital-asset perpetuals & C-4 multi-factor benchmark
│   ├── trial_count_calibration.py            # Deflated Sharpe benchmark vs the realised best Sharpe of unskilled trials
│   ├── free_equity_data_layer.py             # Survivorship-aware S&P 500 panel from free sources
│   ├── factor_risk_model_calibration.py      # Factor risk model vs rolling covariances on a market with a known covariance
│   ├── factor_risk_model_real_prices.py      # The same scorecard and backtest on the point-in-time S&P 500 (or --offline)
│   ├── factor_risk_model_industries_countries.py # Finer industries, folded thin industries and country factors against a known truth
│   ├── equity_factor_zoo_real_prices.py      # 132 equity factors and eight combinations net of costs, judged together (or --offline)
│   ├── top_picks_real_prices.py              # Lists of 10 and 20 stocks from four models, against stocks of the same risk and the index (or --offline)
│   ├── hedged_learning_real_prices.py        # Ridge and boosted trees trained on hedged labels, six portfolios compared step by step (or --offline)
│   ├── short_selling_factors_real_prices.py  # The five short selling factors on FINRA's data, net of costs, rules fixed first (or --offline)
│   ├── ownership_factors_real_prices.py      # Factors from insiders' trades and fund holdings (SEC), net of costs, rules fixed first (or --offline)
│   └── strategy_cpcv_calibration.py          # In-sample, walk-forward and CPCV Sharpe estimates vs the known truth
├── src/factorlab/
│   ├── analytics/                            # Metrics (PSR/DSR/Romano-Wolf), Performance (Euler), FactorModel (Fama-MacBeth), holdings attribution, capital and drawdowns
│   ├── backtesting/                          # Event-driven causal BacktestEngine (with forward-target horizon purging & holiday_hold_bars), strategy-level CPCV
│   ├── core/                                 # BaseTransform, Pipeline, Rolling/ExpandingTransform, R2PCA
│   ├── data/markets.py                       # EquityMarket: US (20 & 50 leaders) and Eurozone (EURO STOXX 50) market definitions
│   ├── data/sources/                         # SEC EDGAR, Ken French, FRED, ECB, JKP, OpenAP (Hugging Face), Finnhub PIT, FINRA short selling, Yahoo, multi-statement Yahoo PIT + IAS 21 FX, Tiingo, Massive, S&P 500 history
│   ├── data/universe/                        # LiquidityFilter, PointInTimeUniverse, UniverseFilter, survivorship audit
│   ├── execution/                            # Causal holiday-aware Rebalancer
│   ├── factors/
│   │   ├── analysis/                         # Newey-West HAC IC, IC decay, quantile spreads, turnover, net-of-cost returns, tearsheets
│   │   └── library/                          # carry, liquidity, low_risk, reversal, size, skew, trend, value, volatility, equity (145 stock factors, SEC filing columns, FINRA short selling, insiders and fund holdings)
│   ├── features/                             # Betas, Residuals, Ratios + transforms/ (normalization, Lowdin orth, etc.)
│   ├── learning/                             # IPCA, RandomFourierFeaturesRidge, PurgedKFold, CPCV, Regression, SPCA, PPCA, TSA
│   ├── portfolio/
│   │   ├── account/                          # One private account: broker fees and taxes, UCITS funds, euro risk, whole-share orders, simulation, daily page
│   │   ├── construction/                     # PortfolioSort, FMP, PortfolioAnalysis, Weights
│   │   ├── cost_models/                      # FixedCommission, Spread, SquareRootImpact, Funding, TransactionTax, Composite
│   │   └── optimization/                     # 17 optimizers (MinVol, RiskParity, MaxDiv, HRP, HERC, NCO, CVaR, CDaR, BL, MVO, ConstrainedMVO, EPO, GarleanuPedersen, ...), few names with a certified gap, constraint attribution
│   ├── research/                             # sota.py (LW2022 QIS/LIS/GIS, Gerber, Tail Dep, Romano-Wolf, PBO), overfitting.py (TrialRegistry, DSR), planted_signals.py (scores of known skill), regime.py (SJM), signal_monitor.py (daily signal report), factor_zoo.py (factors net of costs, judged together), factor_combination.py (composites, cost-aware & nonlinear RFF SDF, walk-forward models, principal portfolios), hedged_learning.py (hedged labels and portfolios, design ladder), top_picks.py (buy-only lists, long horizons, comparison at the same risk)
│   ├── risk/                                 # FactorRiskModel (industries, countries, styles, GARCH forecast of the market factor, specific risk around scheduled events), thin-group folding, style characteristics, scorecard, GARCH volatility, event calendar helpers, alpha alignment, simulated factor panel
│   ├── risk/estimators/                      # RiskMetrics shrinkage, Gerber, tail dependence, MP denoising & Turbulence
│   ├── signals/                              # OptimalICFactorCombiner, Score/Rank/Quantile/DiscreteSignal, DualSignal
│   ├── strategy/                             # Declarative Strategy configuration
│   ├── targets/                              # ForwardReturns, ExcessReturns, ResidualReturns, TripleBarrierLabels
│   └── visualization/                        # Bundled fonts + plot_series, monthly_returns_heatmap, plot_bar/table/etc., research.py (14 research charts), report.py (HtmlReport)
├── tests/
│   ├── data/                                 # Free data layer: point-in-time, survivorship, parsers, live source checks
│   ├── features/transforms/                  # Unit suites for all feature & signal transforms
│   ├── risk/estimators/                      # Return & risk estimator unit tests
│   ├── test_factorlab_v2_suite.py            # V2 optimizer, cost model, signal & target verification suite
│   ├── test_factorlab_audit_fixes.py         # Multi-pass numerical, edge-case & invariance regression suite
│   ├── test_factorlab_methodology_v3.py      # Causal rolling OOS, Euler attribution, HERC & HAC methodology suite
│   ├── test_factorlab_sota_2026_extensions.py # 2026 SOTA factors, Gerber, SJM, CDaR, BL, IPCA, RFF & IC combiner suite
│   ├── test_engine_realism.py                # Delisting, universe, execution lag, fills, trade limits, failures, walk-forward refits
│   ├── test_engine_cpcv.py                   # Strategy-level CPCV: purging, path assembly, leakage, registry logging
│   ├── test_no_lookahead_factor_library.py   # Generic future-data perturbation test across the whole factor library
│   ├── test_net_of_cost_factor_analysis.py   # IC decay, net-of-cost factor portfolios, cost sensitivity
│   ├── test_overfitting_controls.py          # Effective trials, Deflated Sharpe, Sharpe difference test, TrialRegistry
│   ├── test_performance_attribution.py       # Attribution that adds up, its error against the truth, the nested split, selection, sizing and timing
│   ├── test_capital.py                       # Growth under an uncertain Sharpe ratio, drawdown odds against simulation, the drawdown rule, the smallest account
│   ├── test_beta_factor.py                   # The beta factor honours its window type
│   ├── test_sharpe_statistics.py             # Sharpe variance with serial correlation against simulation, deflation, minimum track record, power, false discovery rates
│   ├── test_data_snooping.py                 # Rademacher and simultaneous bounds, empirical-Bayes shrinkage and q-values on populations with a known truth
│   ├── test_selection_inference.py           # Coverage and median-unbiasedness given the winner, truncation points against scipy, ties, copies, unit invariance
│   ├── test_rebalance_timing.py              # Every table column recomputed independently, tranches, part of the offsets, refusals
│   ├── test_whole_share_portfolio.py         # Whole-share search against every possible portfolio, order costs, cash, lots, holdings kept
│   ├── test_forecast_uncertainty.py          # Interval coverage with shared shocks and overlapping targets, worst-case portfolio against a reference solver
│   ├── test_complexity_audit.py              # Forecast weights that reproduce the forecasts, effective parameters, the planted reversal
│   ├── test_promotion_ledger.py              # False promotions under daily reading and adaptive births, years to promotion against simulation, the alarm, the file
│   ├── test_minimum_variance.py              # Minimum-variance weights against closed forms and KKT conditions, variance test size and power, walk-forward accounting
│   ├── test_risk_dynamic_covariance.py       # Iterated EWMA against explicit sums, combination weights against CVXPY, missing values, the factor covariance overlay, no later data
│   ├── test_epo_optimizer.py                 # EPO closed forms, equality with mean-variance at zero shrinkage, causal choice of the shrinkage, engine run
│   ├── test_portfolio_shrinkage.py           # Leave-one-out ridge returns against refits, UPSA first-order conditions, three-fund utility against theory, walk-forward causality
│   ├── test_short_selling_factors.py         # The five short selling factors against independent computations, splits, spin-offs, no value before dissemination
│   ├── test_short_selling_example.py         # The real-data test of the short selling factors on invented data with and without an effect
│   ├── test_ownership_factors.py             # Factors from insiders and fund holdings, and the residual reversal, against independent computations
│   ├── test_fund_crowding.py                 # Crowding exposure: the value by hand, no future data, a simulated market whose crowded stocks move together
│   ├── test_ownership_example.py             # The real-data test of the ownership factors on a simulated market, the rule of the verdict
│   ├── test_factor_risk_model.py             # Factor risk model against a simulated truth, scorecard, causality
│   ├── test_constrained_mvo.py               # Tracking-error, factor, group and turnover constraints, relaxation, engine run
│   ├── test_few_names.py                     # Few-names portfolios against every possible set, the bound, smallest positions, the fee frontier
│   ├── test_top_picks_optimizer.py           # Replacement band against other bands and simulated lists, the plan, swaps worth what they say, costs by stock, engine run
│   ├── test_garleanu_pedersen_step.py        # Trading every few bars: the best rate and sleeve sizes against the exact utility
│   ├── test_planted_signals.py               # Scores with the information coefficient and memory asked for, the placebo, rules told apart
│   ├── test_constraint_attribution.py        # Parts of a portfolio that add up, shadow prices against finite differences, transfer coefficient
│   ├── test_risk_alignment.py                # Alignment test on markets with and without a missing factor, the corrected covariance, no later data
│   ├── test_factor_risk_groups.py            # Country factors, folded thin industries, factors that leave and come back
│   ├── test_factor_risk_structure.py         # How many factors a universe carries: the budget, groups pooled or dropped, styles that are known and last a month
│   ├── test_daily_alpha_risk_sizing.py       # The daily alpha example's risk model sized to its universe: 20 and 50 stocks, short ticker lists, missing capitalizations
│   ├── test_factor_risk_model_example.py     # Smoke test of the calibration example
│   ├── test_factor_risk_model_industries_example.py # Smoke test of the industries and countries example
│   ├── test_factor_risk_model_real_prices_example.py # Real-price example offline, and its data repairs on known cases
│   ├── test_style_characteristics.py         # Style characteristics against per-asset references, causality
│   ├── test_style_characteristics_wide.py    # The seven further styles (non-linear size and beta to profitability), the two exposure helpers
│   ├── test_later_styles.py                  # Earnings quality, earnings variability and investment quality against references on known accounts; filing dates respected
│   ├── test_macro_sensitivities.py           # Macro shocks and sensitivities against a reference regression, a simulated market with macro factors, the tilt test and its placebo
│   ├── test_mosaic_permutation.py            # Mosaic permutation test: tile regressions, exposures known before a batch, uniform p-values under the null, a missing factor found, tiles of two bars for exposures that move
│   ├── test_factor_risk_diagnostics.py       # Stability, variance inflation and coverage of the style exposures
│   ├── test_risk_model_periods.py            # Scorecard by period
│   ├── test_risk_bias_tests.py               # Tests of the USE4 notes on known answers: rolling bias and MRAD, optimized portfolios, every factor, specific risk by decile, predicted betas
│   ├── test_risk_volatility.py               # GARCH(1,1) and its asymmetric form: parameters recovered, horizon forecast against simulated futures, out of sample, missing returns
│   ├── test_factor_risk_market_vol.py        # The market factor's own volatility forecast: scaling identities, a simulated GARCH market, the horizon, forecasters of one's own
│   ├── test_factor_risk_serial.py            # Newey-West lags of volatilities, correlations and specific risk on markets with known serial correlation; the regime adjustment measures one bar
│   ├── test_risk_model_paired_tests.py       # Paired tests of two risk models on forecasts wrong by a known factor: size and t-statistic, overlapping forecasts, scorecards compared later
│   ├── test_factor_risk_short_history.py     # Fitted values for missing exposures and the structural specific risk of short histories on markets where both are known; what must not change; the regime adjustment read from full histories
│   ├── test_factor_risk_events.py            # Specific risk around scheduled events on markets where the multiple of every event is known; what must not change; calendars that are wrong, silent or changed; the calendar helpers
│   ├── test_factor_risk_regime.py            # The fading volatility multiplier: closed forms, the horizon, equality with today's rule at persistence one
│   ├── test_risk_linking.py                  # Two markets joined: each block kept, a covariance matrix whatever the inputs, known correlation recovered, the account's risk
│   ├── test_risk_residual_factors.py         # Principal components of specific returns: variances kept, a hidden industry found, no later data
│   ├── test_statistical_risk_model.py        # A risk model from returns alone and averages of models, on data with a known covariance
│   ├── test_factor_risk_stage_example.py     # The risk model stage of the equities example: factor budget, styles left out, thin data, a closed exchange
│   ├── test_equities_example_offline.py      # The equities example on a simulated market: all stages, charts, daily runs on consecutive days
│   ├── test_eurozone_example_offline.py      # The Eurozone run offline: calendar, ECB rate and fallbacks, currencies, taxes, daily run over a Milan holiday
│   ├── test_eurozone_end_to_end_live.py      # Live Eurozone daily run (Yahoo and the ECB), skipped when a host is unreachable
│   ├── test_daily_alpha_forecast_and_portfolio.py # Multi-statement Yahoo PIT + IAS 21 FX, GarleanuPedersenOptimizer & daily alpha runner (US & Eurozone)
│   ├── account/                              # Private account: fees and taxes against hand calculations, whole-share optimizer against full enumeration, no later data in the simulation, holdings file, where the result comes from
│   ├── test_daily_alpha_account_mode.py      # --account fineco offline from prices to orders, files and exit code, settings refused before any work
│   ├── test_daily_alpha_data_and_orders.py   # Missing bars and capitalizations, companies with a new SEC number, idle cash, holdings without a price, keys kept out of messages
│   ├── test_research_charts.py               # Research charts and their colour rules
│   ├── test_signal_monitor.py                # Factor evidence, snapshot, what-is-new logic, state file, HTML report
│   ├── test_equity_factor_library.py         # Every equity factor (145): closed forms, no future data, filings, simulated market
│   ├── test_factor_zoo.py                    # Planted factor found, noise not, costs, corrections, registry
│   ├── test_factor_combination.py            # Composites, cost-aware & nonlinear RFF SDF, walk-forward models and principal portfolios against known answers
│   ├── test_top_picks.py                     # The selling rule by hand, returns at given exposures, skill against beta, no future data
│   ├── test_top_picks_example.py             # The top picks example offline
│   ├── test_hedged_learning.py               # Label and portfolio identity, forecast risk, no future data, planted effect, costs of given weights
│   ├── test_hedged_learning_example.py       # The hedged learning example offline
│   ├── test_equity_factor_zoo_example.py     # The factor zoo example offline, its cost model, panel assembly without network
│   └── test_yfinance_end_to_end_example.py   # Live yfinance 11-stage end-to-end integration test
└── pyproject.toml
```

### Running the Verification Suite

```bash
# Run the complete verification suite (live yfinance / SEC / FRED / ECB / Ken French checks skip when offline)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pytest tests -q

# Run the 2026 SOTA extensions & live yfinance US Equities/ETF suites
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pytest \
    tests/test_factorlab_sota_2026_extensions.py \
    tests/test_yfinance_end_to_end_example.py -v

# Run core quantitative methodology & invariance suites
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 pytest \
    tests/test_factorlab_v2_suite.py \
    tests/test_factorlab_audit_fixes.py \
    tests/test_factorlab_methodology_v3.py -v
```

```bash
# Run the free data layer suite. The offline tests need no network; the live checks
# compare the real services with public figures and need SEC_USER_AGENT for the SEC ones,
# TIINGO_API_KEY and MASSIVE_API_KEY for the delisted-price ones (skipped without them).
SEC_USER_AGENT="Your Name you@example.com" pytest tests/data -v
```

---

## 9. Academic References

FactorLab's estimators, optimizers, and statistical tests implement peer-reviewed formulations from the quantitative finance literature:

- **Amihud, Y. (2002).** *Illiquidity and stock returns: cross-section and time-series effects.* Journal of Financial Markets, 5(1), 31–56.
- **Andrews, D. W. K., & Monahan, J. C. (1992).** *An Improved Heteroskedasticity and Autocorrelation Consistent Covariance Matrix Estimator (`sharpe_vector_covariance`).* Econometrica, 60(4), 953–966.
- **Andrews, I., Kitagawa, T., & McCloskey, A. (2024).** *Inference on Winners (`winner_inference`).* Quarterly Journal of Economics, 139(1), 305–358.
- **Ang, A., Chen, J., & Xing, Y. (2006).** *Downside Risk (`DownsideBeta`).* Review of Financial Studies, 19(4), 1191–1239.
- **Antonacci, G. (2014).** *Dual Momentum Investing: An Innovative Strategy for Higher Returns with Lower Risk.* McGraw-Hill.
- **Antón, M., Cohen, R. B., & Polk, C. (2021).** *Best Ideas (`fund_conviction`).* Working paper.
- **Ardia, D., Guidotti, E., & Kroencke, T. A. (2024).** *Efficient Estimation of Bid-Ask Spreads from Open, High, Low, and Close Prices (`EDGE`).* Journal of Financial Economics, 161, 103916.
- **Asquith, P., Pathak, P. A., & Ritter, J. R. (2005).** *Short Interest, Institutional Ownership, and Stock Returns (`short_interest_ratio`).* Journal of Financial Economics, 78(2), 243–276.
- **Baldi-Lanfranchi, F., Collin-Dufresne, P., & Daniel, K. (2026).** *Asymmetric Reversals (`asymmetric_residual_reversal`).* NBER Working Paper 35840.
- **Bailey, D. H., & López de Prado, M. (2012).** *The Sharpe Ratio Efficient Frontier (`PSR` & `MinTRL`).* Journal of Risk, 15(2), 3–44.
- **Bailey, D. H., & López de Prado, M. (2014).** *The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality (`DSR`).* Journal of Portfolio Management, 40(5), 94–107.
- **Bailey, D. H., Borwein, J., López de Prado, M., & Zhu, Q. J. (2017).** *The Probability of Backtest Overfitting (`CSCV PBO`).* Journal of Computational Finance, 20(4), 39–69.
- **Bali, T. G., Cakici, N., & Whitelaw, R. F. (2011).** *Maxing out: Stocks as lotteries and the cross-section of expected returns.* Journal of Financial Economics, 99(2), 427–446.
- **Barra (2004).** *Barra Risk Model Handbook ("Covariance matrix scaling: computing market volatility", `market_vol`).* Barra, Inc.
- **Barroso, P., & Santa-Clara, P. (2015).** *Momentum has its moments (`constant_risk_weights`).* Journal of Financial Economics, 116(1), 111–120.
- **Beaver, W. H. (1968).** *The Information Content of Annual Earnings Announcements (`event_col`).* Journal of Accounting Research, 6, 67–92.
- **Beaver, W. H., McNichols, M. F., & Wang, Z. Z. (2018).** *The information content of earnings announcements: new insights from intertemporal and cross-sectional behavior (`event_col`).* Review of Accounting Studies, 23(1), 95–135.
- **Benhamou, E., Ohana, J.-J., Guez, B., Setrouk, E., Saadi, C., & Jacquot, T. (2026).** *Can We Stop the Backtest Yet? Anytime-Valid Promotion Tests for Adaptive Financial Research Agents (`PromotionLedger`).* arXiv:2611.03384.
- **Benjamini, Y., & Yekutieli, D. (2001).** *The Control of the False Discovery Rate in Multiple Testing under Dependency (`significant_forecasts`, the q-values of `evaluate_factor_zoo`).* Annals of Statistics, 29(4), 1165–1188.
- **Bertsimas, D., & Cory-Wright, R. (2022).** *A Scalable Algorithm for Sparse Portfolio Selection (`max_names`).* INFORMS Journal on Computing, 34(3).
- **Black, F., & Litterman, R. (1992).** *Global Portfolio Optimization (`BlackLittermanOptimizer`).* Financial Analysts Journal, 48(5), 28–43.
- **Blitz, D., van der Grient, B., & van Vliet, P. (2010).** *Fundamental Indexation: Rebalancing Assumptions and Performance (`timing_luck`).* Journal of Index Investing, 1(2), 82–88.
- **Boehmer, E., Jones, C. M., & Zhang, X. (2008).** *Which Shorts Are Informed? (`short_volume_ratio`).* Journal of Finance, 63(2), 491–527.
- **Bollerslev, T. (1986).** *Generalized Autoregressive Conditional Heteroskedasticity (`fit_garch`, `GarchVolatility`).* Journal of Econometrics, 31(3), 307–327.
- **Bollerslev, T., Li, S. Z., & Zhao, B. (2020).** *Good Volatility, Bad Volatility, and the Cross Section of Stock Returns (`signed_jump_asymmetry`).* Journal of Financial and Quantitative Analysis, 55(3), 751–781.
- **Bollerslev, T., Patton, A. J., & Quaedvlieg, R. (2022).** *Realized Semibetas: Disentangling "Good" and "Bad" Downside Risks (`realized_semibeta`).* Journal of Financial Economics, 144(1), 227–246.
- **Bollerslev, T., & Wooldridge, J. M. (1992).** *Quasi-Maximum Likelihood Estimation and Inference in Dynamic Models with Time-Varying Covariances (normal likelihood under fat tails, `fit_garch`).* Econometric Reviews, 11(2), 143–172.
- **Bonami, P., & Lejeune, M. A. (2009).** *An Exact Solution Approach for Portfolio Optimization Problems Under Stochastic and Integer Constraints (`whole_share_portfolio`).* Operations Research, 57(3), 650–670.
- **Brown, G., Howard, P., & Lundblad, C. (2022).** *Crowded Trades and Tail Risk (`fund_crowding`).* Review of Financial Studies, 35(7), 3231–3271.
- **Brown, S. J., Goetzmann, W., Ibbotson, R. G., & Ross, S. A. (1992).** *Survivorship Bias in Performance Studies (`audit_survivorship`).* Review of Financial Studies, 5(4), 553–580.
- **Chekhlov, A., Uryasev, S., & Zabarankin, M. (2005).** *Drawdown Measure in Portfolio Optimization (`CDaROptimizer`).* International Journal of Theoretical and Applied Finance, 8(1), 13–58.
- **Chen, A. Y. (2022).** *Most Claimed Statistical Findings in Cross-Sectional Return Predictability Are Likely True (`easy_fdr_bound`).* arXiv:2206.15365.
- **Chen, A. Y., & Zimmermann, T. (2020).** *Publication Bias and the Cross-Section of Stock Returns (`empirical_bayes_shrinkage`).* Review of Asset Pricing Studies, 10(2), 249–289.
- **Chen, J., Hong, H., & Stein, J. C. (2002).** *Breadth of Ownership and Stock Returns (`ownership_breadth_change`).* Journal of Financial Economics, 66(2–3), 171–205.
- **Chen, N.-F., Roll, R., & Ross, S. A. (1986).** *Economic Forces and the Stock Market (`macro_sensitivities`).* Journal of Business, 59(3), 383–403.
- **Chen, Y., Da, Z., & Huang, D. (2019).** *Arbitrage Trading: The Long and the Short of It (`abnormal_fund_ownership`, `net_arbitrage_trading`).* Review of Financial Studies, 32(4), 1608–1646.
- **Chernoff, H., & Petkau, A. J. (1986).** *Numerical Solutions for Bayes Sequential Decision Problems (`replacement_band(look_every=...)`).* SIAM Journal on Scientific and Statistical Computing, 7(1), 46–59.
- **Choueifaty, Y., & Coignard, Y. (2008).** *Toward Maximum Diversification.* Journal of Portfolio Management, 35(1), 40–51.
- **Clarke, R., de Silva, H., & Thorley, S. (2002).** *Portfolio Constraints and the Fundamental Law of Active Management (`transfer_coefficient`).* Financial Analysts Journal, 58(5), 48–66.
- **Cohen, L., Malloy, C., & Pomorski, L. (2012).** *Decoding Inside Information (`insider_opportunistic_trading`).* Journal of Finance, 67(3), 1009–1043.
- **Cooper, M. J., Gulen, H., & Schill, M. J. (2008).** *Asset Growth and the Cross-Section of Stock Returns (`investment_quality`).* Journal of Finance, 63(4), 1609–1651.
- **Corwin, S. A., & Schultz, P. (2012).** *A Simple Way to Estimate Bid-Ask Spreads from Daily High and Low Prices.* Journal of Finance, 67(2), 719–760.
- **Cosemans, M., & Frehen, R. (2021).** *Salience theory and stock prices (`Salience`, `salience_theory`).* Journal of Financial Economics, 140(2), 460–483.
- **Da, Z., Gurun, U. G., & Warachka, M. (2014).** *Frog in the Pan: Continuous Information and Momentum (`InformationDiscreteness`, `frog_in_the_pan`).* Review of Financial Studies, 27(7), 2171–2218.
- **DeMiguel, V., Garlappi, L., Nogales, F. J., & Uppal, R. (2009).** *A Generalized Approach to Portfolio Optimization (`min_effective_holdings`).* Management Science, 55(5), 798–812.
- **Dichev, I. D. (1998).** *Is the Risk of Bankruptcy a Systematic Risk? (`ohlson_o_score`).* Journal of Finance, 53(3), 1131–1147.
- **Diebold, F. X., & Mariano, R. S. (1995).** *Comparing Predictive Accuracy (`compare_risk_models(baseline=...)`).* Journal of Business & Economic Statistics, 13(3), 253–263.
- **Diether, K. B., Lee, K.-H., & Werner, I. M. (2009).** *Short-Sale Strategies and Return Predictability (`short_volume_ratio`).* Review of Financial Studies, 22(2), 575–607.
- **Ding, Z., & Martin, R. D. (2017).** *The Fundamental Law of Active Management: Redux (`plan_top_picks`).* Journal of Empirical Finance, 43, 91–114.
- **Dixit, A. (1989).** *Entry and Exit Decisions under Uncertainty (`replacement_band`).* Journal of Political Economy, 97(3), 620–638.
- **Dom, M. S., Howard, C., Jansen, M., & Lohre, H. (2025).** *Beyond GMV: The Relevance of Covariance Matrix Estimation for Risk-Based Portfolio Construction (`minimum_variance_test`).* Quantitative Finance, 25(3), 403–419.
- **Driscoll, J. C., & Kraay, A. C. (1998).** *Consistent Covariance Matrix Estimation with Spatially Dependent Panel Data (`panel_forecast_uncertainty`).* Review of Economics and Statistics, 80(4), 549–560.
- **Dubinsky, A., Johannes, M., Kaeck, A., & Seeger, N. J. (2019).** *Option Pricing of Earnings Announcement Risks (`event_col`).* Review of Financial Studies, 32(2), 646–687.
- **Engle, R., & Colacito, R. (2006).** *Testing and Valuing Dynamic Correlations for Asset Allocation (minimum-variance test in `evaluate_risk_model`).* Journal of Business & Economic Statistics, 24(2), 238–253.
- **Engle, R., & Mezrich, J. (1996).** *GARCH for Groups (variance targeting, `fit_garch`).* Risk, 9(8), 36–40.
- **Fama, E. F., & French, K. R. (1997).** *Industry Costs of Equity (`sic_to_industry`, `KenFrenchLibrary`).* Journal of Financial Economics, 43(2), 153–193.
- **Fama, E. F., & MacBeth, J. D. (1973).** *Risk, Return, and Equilibrium: Empirical Tests.* Journal of Political Economy, 81(3), 607–636.
- **Frangioni, A., & Gentile, C. (2006).** *Perspective Cuts for a Class of Convex 0–1 Mixed Integer Programs (`max_names`).* Mathematical Programming, 106, 225–236.
- **Frongello, A. S. B. (2002).** *Attribution Linking: Proofed and Clarified (`link_parts`).* Journal of Performance Measurement, 7(1), 54–67.
- **Gârleanu, N., & Pedersen, L. H. (2013).** *Dynamic Trading with Predictable Returns and Transaction Costs (`GarleanuPedersenOptimizer`; `trade_rate` in `net_portfolio_returns`).* Journal of Finance, 68(6), 2309–2340.
- **George, T. J., & Hwang, C.-Y. (2004).** *The 52-Week High and Momentum Investing (`High52Week`, `high_52_week`).* Journal of Finance, 59(5), 2145–2176.
- **Gerber, S., Markowitz, H., Ernst, P. A., Miao, Y., Javid, B., & Sargen, P. (2022).** *The Gerber Statistic: A Robust Co-Movement Measure for Portfolio Optimization (`gerber_statistic`, `gerber_covariance`).* Journal of Portfolio Management, 48(3), 87–102.
- **Glosten, L. R., Jagannathan, R., & Runkle, D. E. (1993).** *On the Relation between the Expected Value and the Volatility of the Nominal Excess Return on Stocks (`market_vol="gjr"`, `fit_garch(asymmetric=True)`).* Journal of Finance, 48(5), 1779–1801.
- **Goyal, A., & Wahal, S. (2015).** *Is Momentum an Echo? (`echo_momentum`).* Journal of Financial Economics, 116(2), 279–297.
- **Hansen, P. R., & Lunde, A. (2005).** *A Forecast Comparison of Volatility Models: Does Anything Beat a GARCH(1,1)? (`GarchVolatility`).* Journal of Applied Econometrics, 20(7), 873–889.
- **Harvey, C. R., Liu, Y., & Zhu, H. (2016).** *... and the Cross-Section of Expected Returns (Multiple Testing & BHY FDR).* Review of Financial Studies, 29(1), 5–68.
- **Harvey, C. R., & Siddique, A. (2000).** *Conditional Skewness in Asset Pricing Tests (`Coskewness`, `coskewness`).* Journal of Finance, 55(3), 1263–1295.
- **Hentschel, L. (2025).** *The Best of Both: Hybrid Fundamental and Statistical Risk Models (statistical factors on a fundamental model's residuals, section 5.7).* Working paper, November 2025.
- **Heston, S. L., & Sadka, R. (2008).** *Seasonality in the Cross-Section of Stock Returns (tested as a risk style, section 5.7).* Journal of Financial Economics, 87(2), 418–445.
- **Hoffstein, C., Sibears, D., & Faber, N. (2019).** *Rebalance Timing Luck: The Difference between Hired and Fired (`timing_luck`).* Journal of Index Investing, 10(1), 27–36.
- **Hong, C. Y., & Li, F. W. (2019).** *The Information Content of Sudden Insider Silence (`insider_silence`).* Journal of Financial and Quantitative Analysis, 54(4), 1499–1538.
- **Hong, H., Li, W., Ni, S. X., Scheinkman, J. A., & Yan, P. (2015).** *Days to Cover and Stock Returns (`days_to_cover`).* NBER Working Paper 21166.
- **Huang, D., Jiang, F., Tong, G., Tu, J., & Zhou, G. (2022).** *Scaled PCA: A New Approach to Dimension Reduction (`SPCA`).* Management Science, 68(3), 1678–1695.
- **Idzorek, T. M. (2005).** *A Step-by-Step Guide to the Black-Litterman Model: Incorporating User-Specified Confidence Levels.* Zephyr Associates.
- **Jagannathan, R., & Ma, T. (2003).** *Risk Reduction in Large Portfolios: Why Imposing the Wrong Constraints Helps (`ConstrainedMeanVarianceOptimizer`).* Journal of Finance, 58(4), 1651–1683.
- **Jegadeesh, N., & Titman, S. (1993).** *Returns to Buying Winners and Selling Losers: Implications for Stock Market Efficiency (overlapping holding-period cohorts in `net_factor_returns`).* Journal of Finance, 48(1), 65–91.
- **Johansson, K., Ogut, M. G., Pelger, M., Schmelzer, T., & Boyd, S. (2023).** *A Simple Method for Predicting Covariance Matrices of Financial Returns (`IteratedEWMA`, `CombinedIEWMA`, `FactorCovarianceOverlay`).* Foundations and Trends in Econometrics, 12(4), 324–407.
- **Kellerer, H., Mansini, R., & Speranza, M. G. (2000).** *Selecting Portfolios with Fixed Costs and Minimum Transaction Lots (`whole_share_portfolio`).* Annals of Operations Research, 99, 287–304.
- **Kelly, B. T., Malamud, S., & Pedersen, L. H. (2023).** *Principal Portfolios (`principal_portfolios`).* Journal of Finance, 78(1), 347–387.
- **Kelly, B. T., Malamud, S., & Zhou, K. (2024).** *The Virtue of Complexity in Return Prediction (`RandomFourierFeaturesRidge`).* Journal of Finance, 79(1), 459–503.
- **Kelly, B. T., Pruitt, S., & Su, Y. (2019).** *Characteristics are covariances: A unified model of risk and return (`IPCA`).* Journal of Financial Economics, 134(3), 501–524.
- **Kelly, B., Malamud, S., Pourmohammadi, M., & Trojani, F. (2026).** *Universal Portfolio Shrinkage (`upsa_weights`).* Review of Financial Studies, doi 10.1093/rfs/hhag084.
- **Kinlaw, W., & Turkington, D. (2013).** *Correlation Surprise.* Journal of Asset Management, 14(6), 385–399.
- **Klein, R. F., & Chow, V. (2013).** *Orthogonalized Factors and Systematic Risk Decompositions (Symmetric Löwdin Orthogonalization).* Quarterly Review of Economics and Finance, 53(2), 175–187.
- **Kozak, S., & Nagel, S. (2023).** *When do cross-sectional asset pricing factors span the stochastic discount factor? (`hedged_labels`, `hedged_portfolio_weights`).* NBER Working Paper 31275.
- **Kritzman, M., & Li, Y. (2010).** *Skulls, Financial Turbulence, and Risk Management.* Financial Analysts Journal, 66(5), 30–41.
- **Lakonishok, J., Shleifer, A., & Vishny, R. W. (1994).** *Contrarian Investment, Extrapolation, and Risk (`sales_growth`, `cash_flow_yield`, `free_cash_flow_yield`).* Journal of Finance, 49(5), 1541–1578.
- **Lassance, N., Vanderveken, R., & Vrins, F. (2024).** *On the Combination of Naive and Mean-Variance Portfolio Strategies (`three_fund_rule`).* Journal of Business & Economic Statistics, 42(3), 875–889.
- **Ledoit, O., & Wolf, M. (2004).** *A well-conditioned estimator for large-dimensional covariance matrices.* Journal of Multivariate Analysis, 88(2), 365–411.
- **Ledoit, O., & Wolf, M. (2008).** *Robust Performance Hypothesis Testing with the Sharpe Ratio (`sharpe_difference_test`).* Journal of Empirical Finance, 15(5), 850–859.
- **Ledoit, O., & Wolf, M. (2011).** *Robust Performances Hypothesis Testing with the Variance (`variance_difference_test`).* Wilmott, 2011(55), 86–89.
- **Ledoit, O., & Wolf, M. (2020).** *Analytical nonlinear shrinkage of large-dimensional covariance matrices.* Annals of Statistics, 48(5), 3043–3065.
- **Ledoit, O., & Wolf, M. (2022).** *Quadratic shrinkage for large covariance matrices (`QIS`, `LIS`, `GIS`).* Bernoulli, 28(3), 1519–1547.
- **Ledoit, O., Wolf, M., & Zhao, Z. (2019).** *Efficient sorting: a more powerful test for cross-sectional anomalies.* Journal of Financial Econometrics, 17(4), 645–686.
- **Lee, J. D., Sun, D. L., Sun, Y., & Taylor, J. E. (2016).** *Exact Post-Selection Inference, with Application to the Lasso (`winner_inference`).* Annals of Statistics, 44(3), 907–927.
- **Lee, J.-H., & Stefek, D. (2008).** *Do Risk Factors Eat Alphas? (`alignment_test`).* Journal of Portfolio Management, 34(4).
- **Liao, Y., Ma, X., Neuhierl, A., & Schilling, L. (2025).** *The Uncertainty of Machine Learning Predictions in Asset Pricing (`panel_forecast_uncertainty`, `uncertainty_averse_weights`).* arXiv:2503.00549.
- **López de Prado, M. (2016).** *Building Diversified Portfolios that Outperform Out-of-Sample (`HRP`).* Journal of Portfolio Management, 42(4), 59–69.
- **López de Prado, M. (2018).** *Advances in Financial Machine Learning* (Triple-Barrier Method, Purged K-Fold, CPCV). Wiley.
- **López de Prado, M. (2019).** *A Robust Estimator of the Efficient Frontier (`NCO`).* SSRN Working Paper 3469961.
- **López de Prado, M. (2020).** *Machine Learning for Asset Managers* (Marchenko-Pastur RMT Denoising & Detoning). Cambridge University Press.
- **López de Prado, M., & Lewis, M. J. (2019).** *Detection of False Investment Strategies Using Unsupervised Learning Methods (`effective_n_trials`, ONC).* Quantitative Finance, 19(9), 1555–1565.
- **López de Prado, M., Lipton, A., & Zoonekynd, V. (2026).** *Sharpe Ratio Inference: A New Standard for Decision Making and Reporting (`sharpe_inference`).* Journal of Portfolio Management, 52(6), 6–50.
- **Lou, D., Polk, C., & Skouras, S. (2019).** *A Tug of War: Overnight Versus Intraday Expected Returns (`OvernightMomentum`, `overnight_reversal_1m`).* Journal of Financial Economics, 134(1), 192–213.
- **MacKinnon, J. G., Nielsen, M. Ø., & Webb, M. D. (2023).** *Cluster-Robust Inference: A Guide to Empirical Practice (leave-one-date-out residuals of `panel_forecast_uncertainty`).* Journal of Econometrics, 232(2), 272–299.
- **Menchero, J., Orr, D. J., & Wang, J. (2011).** *The Barra US Equity Model (USE4): Methodology Notes (`FactorRiskModel`).* MSCI.
- **Menchero, J., Wang, J., & Orr, D. J. (2012).** *Improving Risk Forecasts for Optimized Portfolios (eigenfactor adjustment).* Financial Analysts Journal, 68(3), 40–50.
- **Moreira, A., & Muir, T. (2017).** *Volatility-managed portfolios (scaled by the inverse of the variance; `constant_risk_weights` scales by the volatility).* Journal of Finance, 72(4), 1611–1644.
- **Nagel, S. (2025).** *Seemingly Virtuous Complexity in Return Prediction (`complexity_audit`).* Becker Friedman Institute Working Paper 2025-104.
- **Newey, W. K., & West, K. D. (1987).** *A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix (`nw_lags`, `corr_nw_lags`, `specific_nw_lags`).* Econometrica, 55(3), 703–708.
- **Newey, W. K., & West, K. D. (1994).** *Automatic Lag Selection in Covariance Matrix Estimation (lags of the paired tests).* Review of Economic Studies, 61(4), 631–653.
- **Novy-Marx, R., & Velikov, M. (2016).** *A Taxonomy of Anomalies and Their Trading Costs (`net_factor_returns`, `cost_sensitivity`).* Review of Financial Studies, 29(1), 104–147.
- **Ohlson, J. A. (1980).** *Financial Ratios and the Probabilistic Prediction of Bankruptcy (`ohlson_o_score`).* Journal of Accounting Research, 18(1), 109–131.
- **Paleologo, G. A. (2021).** *Advanced Portfolio Management (`attribute_performance`, `factorlab.analytics.capital`).* Wiley.
- **Paleologo, G. A. (2025).** *The Elements of Quantitative Investing (`FactorRiskModel`, `evaluate_risk_model`, `rademacher_antiserum`, `attribute_performance`, `link_factor_covariances`).* Wiley.
- **Pástor, L., & Stambaugh, R. F. (2003).** *Liquidity Risk and Expected Stock Returns (`PastorStambaughLiquidity`).* Journal of Political Economy, 111(3), 642–685.
- **Patton, A. J. (2011).** *Volatility Forecast Comparison Using Imperfect Volatility Proxies (`qlike`).* Journal of Econometrics, 160(1), 246–256.
- **Patton, A. J., & Verardo, M. (2012).** *Does Beta Move with News? Firm-Specific Information Flows and Learning about Profitability (betas on announcement days, `event_col`).* Review of Financial Studies, 25(9), 2789–2839.
- **Pedersen, L. H., Babu, A., & Levine, A. (2021).** *Enhanced Portfolio Optimization (`EnhancedPortfolioOptimizer`).* Financial Analysts Journal, 77(2), 124–151.
- **Pontiff, J., & Woodgate, A. (2008).** *Share Issuance and Cross-Sectional Returns (`investment_quality`).* Journal of Finance, 63(2), 921–945.
- **Qian, E. E., Hua, R. H., & Sorensen, E. H. (2007).** *Quantitative Equity Portfolio Management: Modern Techniques and Applications* (`OptimalICFactorCombiner`). Chapman & Hall/CRC.
- **Qontigo (2022).** *Qontigo adds US trading model to Axioma line of global equity factor risk models (an implied-volatility adjustment for the risk around events).* Press release, New York, 3 February 2022.
- **Raffinot, T. (2018).** *The Hierarchical Equal Risk Contribution Portfolio (`HERC`).* SSRN Working Paper 3237540.
- **Rockafellar, R. T., & Uryasev, S. (2000).** *Optimization of Conditional Value-at-Risk (`CVaR`).* Journal of Risk, 2(3), 21–41.
- **Roll, R. (1984).** *A Simple Implicit Measure of the Effective Bid-Ask Spread in an Efficient Market (`RollSpread`).* Journal of Finance, 39(4), 1127–1139.
- **Romano, J. P., & Wolf, M. (2005, 2016).** *Exact and Approximate Stepdown Methods for Multiple Hypothesis Testing (`romano_wolf_stepdown`).* Journal of the American Statistical Association, 100(469), 94–108; Statistics & Probability Letters, 113, 38–40.
- **Rosenberg, B., & Guy, J. (1976).** *Prediction of Beta from Investment Fundamentals (`evaluate_predicted_beta`).* Financial Analysts Journal, 32(3), 60–72 and 32(4), 62–70.
- **Ruelloux, P., Bongiorno, C., & Challet, D. (2025).** *Noise-proofing Universal Portfolio Shrinkage (`avg_upsa_mixture`).* arXiv:2511.10478.
- **Saxena, A., & Stubbs, R. A. (2013).** *The Alpha Alignment Factor: A Solution to the Underestimation of Risk for Optimized Active Portfolios (`AlphaAlignedRiskModel`).* Journal of Risk, 15(3).
- **Sheikh, A. (1996).** *BARRA's Risk Models (predicted against historical betas, `evaluate_predicted_beta`).* BARRA Research Insights.
- **Shin, J., Ramdas, A., & Rinaldo, A. (2024).** *E-detectors: A Nonparametric Framework for Sequential Change Detection (`decay_detector`).* New England Journal of Statistics in Data Science, 2(2), 229–260.
- **Shumway, T. (1997).** *The Delisting Bias in CRSP Data (`BacktestEngine(delisting_return=...)`).* Journal of Finance, 52(1), 327–340.
- **Shu, Y., Yu, C., & Mulvey, J. M. (2024).** *Downside Risk Reduction Using Regime-Switching Signals: A Statistical Jump Model Approach (`StatisticalJumpModel`).* Journal of Asset Management, 25, 493–507.
- **Sloan, R. G. (1996).** *Do Stock Prices Fully Reflect Information in Accruals and Cash Flows about Future Earnings? (`earnings_quality`).* The Accounting Review, 71(3), 289–315.
- **Spector, A., Barber, R. F., Hastie, T., Kahn, R. N., & Candès, E. J. (2024).** *The Mosaic Permutation Test: An Exact and Nonparametric Goodness-of-Fit Test for Factor Models (`mosaic_residuals`, `mosaic_permutation_test`: the test of what a model's residuals still share, section 5.7).* arXiv:2404.15017.
- **Spinu, F. (2013).** *An Algorithm for Computing Risk Parity Weights.* SSRN Working Paper 2297383.
- **Storey, J. D. (2002).** *A Direct Approach to False Discovery Rates (`storey_qvalues`).* Journal of the Royal Statistical Society: Series B, 64(3), 479–498.
- **Stubbs, R. A., & Vandenbussche, D. (2010).** *Constraint Attribution (`attribution`).* Journal of Portfolio Management, 36(4).
- **Tipping, M. E., & Bishop, C. M. (1999).** *Probabilistic Principal Component Analysis (`PPCA`).* Journal of the Royal Statistical Society: Series B, 61(3), 611–622.
- **Titman, S., Wei, K. C. J., & Xie, F. (2004).** *Capital Investments and Stock Returns (`capex_growth`).* Journal of Financial and Quantitative Analysis, 39(4), 677–700.
- **Treynor, J. L., & Black, F. (1973).** *How to Use Security Analysis to Improve Portfolio Selection (Appraisal Ratio).* Journal of Business, 46(1), 66–86.
- **Tzikas, A. E., Candès, E. J., Hastie, T., Boyd, S. P., Kochenderfer, M. J., & Kahn, R. N. (2026).** *Enhancing a Risk Model by Adding Transient Statistical Factors (section 5.7).* arXiv:2605.12977.
- **Ville, J. (1939).** *Étude critique de la notion de collectif (the inequality behind `PromotionLedger` and `factorlab.research.anytime`).* Gauthier-Villars.
- **Wang, H., Dandapanthula, S., & Ramdas, A. (2025).** *Anytime-valid FDR control with the stopped e-BH procedure (`PromotionLedger.shortlist`).* arXiv:2502.08539.
- **Wang, R., & Ramdas, A. (2022).** *False Discovery Rate Control with E-values (`PromotionLedger.shortlist`).* Journal of the Royal Statistical Society B, 84(3), 822–852.
- **Whittle, P. (1988).** *Restless Bandits: Activity Allocation in a Changing World (`replacement_band`).* Journal of Applied Probability, 25(A), 287–298.
- **Yang, D., & Zhang, Q. (2000).** *Drift-Independent Volatility Estimation Based on High, Low, Open, and Close Prices.* Journal of Business, 73(3), 477–492.
- **Zarattini, C., & Pagani, A.** *The Tranching Dilemma: A Cost-Aware Approach to Mitigate Rebalance Timing Luck in Factor Portfolios (number of tranches for a small account; read in summary only).* SSRN Working Paper 5747964.

---

## 10. License

FactorLab is distributed under the **Apache License 2.0**.
