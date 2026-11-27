"""
Fixed & Enhanced BacktestEngine for FactorLab:
    src/factorlab/backtesting/engine.py

Audit Passes 1-5 Fixes:
  - Fixed `StrategyConfig` -> `Strategy`, optional `funding_rate`, single `Rebalancer`.
  - Pass 2: `results["returns"]` records true net return == `account_value.pct_change()`;
    `results["gross_returns"]` tracks pre-cost return separately.
  - Pass 5 Accounting & Bankruptcy Fixes:
      * Weight drift numerator uses `(1.0 + asset_rets)` (not `1.0 + period_returns`)
        because perpetual funding settles in cash equity rather than altering contract notional.
      * Bankruptcy guard uses `if denom > 1e-12 and self.market_value > 1e-12:`
        (NOT `abs(denom) > 1e-12`), preventing negative-denominator weight sign flips
        and zombie leverage after a >=100% wipeout.
      * Validates `initial_capital > 0.0`.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd

from factorlab.execution.rebalancer import Rebalancer
from factorlab.strategy.strategy import Strategy


class BacktestEngine:
    """Main causal time-series backtesting simulation engine for FactorLab V2."""

    def __init__(
        self,
        config: Strategy,
        data: pd.DataFrame,
        initial_capital: float = 1_000_000.0,
        verbose: bool = True,
        ann_factor: int = 365,
    ):
        if float(initial_capital) <= 0.0 or not np.isfinite(float(initial_capital)):
            raise ValueError(f"initial_capital must be finite and > 0, got {initial_capital}.")
        self.config = config
        self.data = data
        self.initial_capital = float(initial_capital)
        self.verbose = verbose
        self.ann_factor = int(ann_factor)

        self.pipeline: Optional[pd.DataFrame] = None
        self.returns: Optional[pd.DataFrame] = None
        self.funding_rate: Optional[pd.DataFrame] = None
        self.prices: Optional[pd.DataFrame] = None
        self.signals: Optional[pd.DataFrame] = None
        self.current_weights: Optional[pd.Series] = None
        self.net_exposure: Optional[pd.Series] = None
        self.gross_exposure: Optional[pd.Series] = None
        self.portfolio_return: Optional[pd.Series] = None
        self.results: Dict[str, pd.DataFrame] = {}

        if self.verbose:
            print(f"Backtesting Engine ready for strategy: {self.config.name}")

    def _compute_pipeline(self) -> pd.DataFrame:
        if self.verbose:
            print("--- Computing data pipeline... ---")
        self.pipeline = self.config.data_pipeline.fit_transform(self.data)
        if self.verbose:
            print("--- Data pipeline complete. ---\n")
        return self.pipeline

    def _validate_pipeline(self) -> None:
        required_columns = {"signal", "ret", "close"}
        if not required_columns.issubset(self.pipeline.columns):
            missing = required_columns - set(self.pipeline.columns)
            raise ValueError(f"Pipeline output is missing required columns: {missing}")

    def _extract_features(self) -> None:
        self.signals = self.pipeline["signal"].unstack().sort_index()
        self.returns = self.pipeline["ret"].unstack().sort_index()
        self.prices = self.pipeline["close"].unstack().sort_index()

        if "funding_rate" in self.pipeline.columns:
            self.funding_rate = (
                self.pipeline["funding_rate"].unstack().sort_index().reindex_like(self.returns).fillna(0.0)
            )
        else:
            self.funding_rate = pd.DataFrame(
                0.0, index=self.returns.index, columns=self.returns.columns, dtype=float
            )

        if self.signals.empty or self.returns.empty or self.prices.empty:
            raise ValueError("Pipeline returned empty signals, returns, or prices.")

    def _initialize_state(self) -> None:
        self.dates = self.signals.index.intersection(self.returns.index).unique().sort_values()
        self.assets = self.returns.columns
        self.market_value = self.initial_capital
        self.current_weights = pd.Series(0.0, index=self.assets, dtype=float)

        self.portfolio_return = pd.Series(np.nan, index=self.dates, dtype=float)
        self.gross_return = pd.Series(np.nan, index=self.dates, dtype=float)
        self.pnl = pd.Series(np.nan, index=self.dates, dtype=float)
        self.funding_pnl = pd.Series(np.nan, index=self.dates, dtype=float)
        self.account_value = pd.Series(np.nan, index=self.dates, dtype=float)
        self.weights = pd.DataFrame(index=self.dates, columns=self.assets, dtype=float)
        self.costs = pd.Series(np.nan, index=self.dates, dtype=float)
        self.turnover = pd.Series(np.nan, index=self.dates, dtype=float)

    def run_backtest(self) -> Dict[str, pd.DataFrame]:
        self._compute_pipeline()
        self._validate_pipeline()
        self._extract_features()
        self._initialize_state()

        min_start_index = int(getattr(self.config.optimizer, "window_size", 1))
        if len(self.dates) <= min_start_index:
            raise ValueError(
                f"Insufficient history ({len(self.dates)} dates) for optimizer window_size={min_start_index}."
            )

        trading_dates = self.dates[min_start_index:]
        start_date = self.dates[min_start_index - 1]
        self.account_value.loc[start_date] = self.initial_capital
        rebalancer = Rebalancer(self.config)

        for i, date_t in enumerate(trading_dates, start=min_start_index):
            date_t_minus_1 = self.dates[i - 1]
            signal_series = self.signals.loc[date_t_minus_1]
            prev_prices = self.prices.loc[date_t_minus_1]
            prev_mv = self.market_value

            if self.market_value <= 1e-12:
                self.current_weights = pd.Series(0.0, index=self.assets, dtype=float)
                self.account_value.loc[date_t] = 0.0
                self.weights.loc[date_t] = self.current_weights
                self.portfolio_return.loc[date_t] = 0.0
                self.gross_return.loc[date_t] = 0.0
                self.pnl.loc[date_t] = 0.0
                self.funding_pnl.loc[date_t] = 0.0
                self.costs.loc[date_t] = 0.0
                self.turnover.loc[date_t] = 0.0
                continue

            try:
                fit_start_index = i - min_start_index
                lookback_returns = self.returns.loc[self.dates[fit_start_index] : date_t_minus_1]

                if rebalancer.is_rebalance_day(date_t, self.dates):
                    if hasattr(self.config.cost_model, "update_market_state"):
                        self.config.cost_model.update_market_state(date=date_t_minus_1)

                    target_weights, transaction_cost = rebalancer.rebalance(
                        lookback_returns=lookback_returns,
                        signal_series=signal_series,
                        current_weights=self.current_weights,
                        prices=prev_prices,
                        market_value=self.market_value,
                    )
                    target_weights = target_weights.reindex(self.assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
                    transaction_cost = float(transaction_cost) if np.isfinite(float(transaction_cost)) else 0.0
                    daily_to = float((target_weights - self.current_weights).abs().sum())
                else:
                    target_weights = self.current_weights.copy()
                    transaction_cost = 0.0
                    daily_to = 0.0

                mv_after_cost = max(self.market_value - transaction_cost, 0.0)
                self.current_weights = target_weights

                asset_rets = self.returns.loc[date_t].reindex(self.assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
                fund_rates = self.funding_rate.loc[date_t].reindex(self.assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
                period_returns = asset_rets - fund_rates

                gross_ret = float((self.current_weights * period_returns).sum())
                fund_ret = float((-self.current_weights * fund_rates).sum())
                trading_pnl = mv_after_cost * gross_ret
                fund_dollar = mv_after_cost * fund_ret

                self.market_value = max(mv_after_cost + trading_pnl, 0.0)
                net_pnl = self.market_value - prev_mv
                net_ret = (self.market_value / prev_mv - 1.0) if prev_mv > 1e-12 else 0.0

                denom = 1.0 + gross_ret
                if denom > 1e-12 and self.market_value > 1e-12:
                    self.current_weights = (self.current_weights * (1.0 + asset_rets)) / denom
                else:
                    self.current_weights = pd.Series(0.0, index=self.assets, dtype=float)

                self.portfolio_return.loc[date_t] = net_ret
                self.gross_return.loc[date_t] = gross_ret
                self.pnl.loc[date_t] = net_pnl
                self.funding_pnl.loc[date_t] = fund_dollar
                self.account_value.loc[date_t] = self.market_value
                self.weights.loc[date_t] = self.current_weights
                self.costs.loc[date_t] = transaction_cost
                self.turnover.loc[date_t] = daily_to

            except Exception as exc:
                if self.verbose:
                    print(f"\nWarning on date {date_t}: {exc}. Carrying state forward.")
                self.account_value.loc[date_t] = self.market_value
                self.weights.loc[date_t] = self.current_weights
                self.portfolio_return.loc[date_t] = 0.0
                self.gross_return.loc[date_t] = 0.0
                self.pnl.loc[date_t] = 0.0
                self.funding_pnl.loc[date_t] = 0.0
                self.costs.loc[date_t] = 0.0
                self.turnover.loc[date_t] = 0.0

        self.results["account_value"] = self.account_value.dropna()
        self.results["returns"] = self.portfolio_return.dropna()
        self.results["gross_returns"] = self.gross_return.dropna()
        self.results["pnl"] = self.pnl.dropna()
        self.results["funding_pnl"] = self.funding_pnl.dropna()
        self.results["weights"] = self.weights.dropna(how="all")
        self.results["t-costs"] = self.costs.dropna()
        self.results["turnover"] = self.turnover.dropna()

        self.gross_exposure = self.results["weights"].abs().sum(axis=1)
        self.net_exposure = self.results["weights"].sum(axis=1)
        return self.results

    def get_summary(self) -> Dict[str, float]:
        if "account_value" not in self.results or self.results["account_value"].empty:
            return {}

        equity = self.results["account_value"]
        daily_returns = self.results["returns"].dropna() if "returns" in self.results else equity.pct_change().dropna()
        total_return = float((equity.iloc[-1] / self.initial_capital) - 1.0)
        n_periods = max(len(daily_returns), 1)
        cagr = float(max(equity.iloc[-1] / self.initial_capital, 0.0) ** (self.ann_factor / n_periods) - 1.0)
        ann_vol = float(daily_returns.std(ddof=1) * np.sqrt(self.ann_factor)) if len(daily_returns) > 1 else 0.0
        sharpe = float((daily_returns.mean() * self.ann_factor) / ann_vol) if ann_vol > 1e-12 else 0.0
        max_dd = float(((equity / equity.cummax()) - 1.0).min())
        total_costs = float(self.results["t-costs"].sum()) if "t-costs" in self.results else 0.0

        return {
            "total_return": total_return,
            "cagr": cagr,
            "annualized_volatility": ann_vol,
            "sharpe_ratio": sharpe,
            "max_drawdown": max_dd,
            "total_t_costs": total_costs,
            "periods": float(len(equity)),
        }
