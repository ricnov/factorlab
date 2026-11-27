![](factorlab_logo.jpeg)

# factorlab

**FactorLab** is a modular, leakage-free Python quantitative research library for transforming raw multi-asset and digital-asset market data into alpha factors, risk estimators, trading signals, optimized portfolios, and realistic transaction-cost-aware backtests.

Designed around a strict scikit-learn `fit()` / `transform()` pipeline contract, FactorLab separates parameter estimation from execution to prevent look-ahead bias across both single-asset (`DatetimeIndex`) and panel (`MultiIndex[date, ticker]`) datasets.

---

## Installation

```bash
pip install factorlab
```

For local development from source:

```bash
git clone https://github.com/systamental/factorlab.git
cd factorlab
pip install -e ".[dev]"
```

---

## Core Architecture (V2)

| Module | Key Components | Highlights |
| :--- | :--- | :--- |
| **`factorlab.core`** | `BaseTransform`, `Pipeline`, `R2PCA` | Single-pass `fit_transform()`, panel-safe grouping utilities. |
| **`factorlab.factors`** | `Trend`, `Carry`, `Value`, `LowRisk`, `Volatility`, `Liquidity`, `Skew`, `Reversal`, `Size` | Includes **Yang-Zhang (2000)** OHLC volatility, **O(T) vectorized EDGE (Ardia et al., 2024)** bid-ask spread estimator, Metcalfe/Zipf/MVRV on-chain value, and **Crypto C-4** factors. |
| **`factorlab.targets`** | `ForwardReturns`, `ExcessReturns`, `ResidualReturns`, `TripleBarrierLabels` | Multi-horizon targets, cross-sectional OLS factor-neutral residuals, and **Lopez de Prado (2018)** volatility-scaled triple-barrier labels. |
| **`factorlab.signals`** | `SignalGenerator`, `ScoreSignal`, `DiscreteQuantileSignal`, `DualSignal` | Bounded continuous transforms (`norm`, `logistic`, `tanh`, exact `adj_norm`), leakage-free discrete quantiles, and **Antonacci (2014)** Dual Momentum. |
| **`factorlab.risk`** | `RiskMetrics` | Linear shrinkage (`ledoit_wolf`, `oas`), **Ledoit & Wolf (2020)** Analytical Nonlinear Shrinkage, **Ledoit & Wolf (2022)** Quadratic/Linear/Geometric-Inverse Shrinkage (**QIS / LIS / GIS**), Marchenko-Pastur denoising, downside semi-covariance, and Turbulence Index. |
| **`factorlab.portfolio`** | `PortfolioOptimizer`, `HRP`, `HERC`, `NCO`, `CVaROptimizer`, `MeanVarianceOptimizer`, `RiskParity`, `MinVolOptimizer`, `MaxDiversification` | Full V2 optimizer suite with `vol_target` scaling, exact **Spinu (2013)** ERC, L1 turnover penalties, dollar-neutral constraints, and CVXPY + SciPy dual backends. |
| **`factorlab.portfolio.cost_models`** | `FixedCommissionModel`, `SpreadCostModel`, `SquareRootImpactModel`, `FundingCostModel`, `CompositeCostModel` | Combines exchange fees, dynamic EDGE/Corwin-Schultz half-spreads, Almgren-Chriss market impact, and perpetual funding / short-borrow costs. |
| **`factorlab.learning`** | `Regression`, `SPCA`, `Classification`, `Forecast`, `PurgedKFold`, `CombinatorialPurgedCV` | Leakage-free purged & embargoed cross-validation alongside walk-forward regression, classification, and Supervised PCA. |
| **`factorlab.analytics`** | `Metrics`, `Performance` | Rolling/expanding risk ratios plus **Probabilistic Sharpe Ratio (PSR)**, **Deflated Sharpe Ratio (DSR)**, **MinTRL**, and **CSCV Probability of Backtest Overfitting (PBO)**. |
| **`factorlab.backtesting`** | `BacktestEngine`, `Rebalancer`, `Strategy` | Causal event loop with automatic dynamic cost-model state updates, optional perpetual funding P&L, and drift-adjusted weights. |

---

## Quickstart Usage

### 1. Compute Factors, Signals & Targets in a Causal Pipeline

```python
import pandas as pd
from factorlab.factors.library.volatility.yang_zhang import YangZhang
from factorlab.factors.library.liquidity.edge import EDGE
from factorlab.targets.labels import TripleBarrierLabels

df = pd.read_csv(
    "tests/datasets/data/binance_perp_fut_prices.csv",
    parse_dates=["date"],
).set_index(["date", "ticker"]).sort_index()

df = EDGE(window_type="rolling", window_size=30).compute(df)
df = YangZhang(window_size=30, output_col="yz_vol").compute(df)
df = TripleBarrierLabels(price_col="close", vol_col="yz_vol", pt_mult=2.0, sl_mult=2.0, max_holding=10).compute(df)
```

### 2. Run a Realistic Backtest with V2 Optimizers & Composite Transaction Costs

```python
from factorlab.portfolio.optimization import PortfolioOptimizer
from factorlab.portfolio.cost_models import (
    FixedCommissionModel, SpreadCostModel, SquareRootImpactModel, CompositeCostModel,
)
from factorlab.strategy import Strategy
from factorlab.backtesting import BacktestEngine
from factorlab.analytics.metrics import Metrics

optimizer = PortfolioOptimizer.create_optimizer(
    method="nco", window_size=90, objective="min_var", denoise=True,
    risk_estimator="ledoit_wolf", vol_target=0.20,
)
cost_model = CompositeCostModel([
    FixedCommissionModel(rate=0.0004),
    SpreadCostModel(spreads=df["EDGE"].unstack(), half_spread_factor=0.5),
    SquareRootImpactModel(volatilities=df["yz_vol"].unstack(), adv=(df["close"] * df["volume"]).unstack().rolling(30).mean()),
])
strategy = Strategy(name="MultiFactor_Crypto_NCO", data_pipeline=my_signal_pipeline, optimizer=optimizer, cost_model=cost_model, rebal_freq="monday")
engine = BacktestEngine(config=strategy, data=df, initial_capital=1_000_000.0)
results = engine.run_backtest()
```

---

## Contributing & License

`factorlab` was created by Systamental and is licensed under the **Apache License 2.0**.
