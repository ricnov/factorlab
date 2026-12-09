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

    @staticmethod
    def _has_stateful_pipeline_steps(pipe) -> bool:
        """Returns True if `pipe` contains fixed-window TS transforms or ML/PCA estimators requiring causal warmup fit."""
        if hasattr(pipe, "steps") and isinstance(pipe.steps, list):
            for _, t in pipe.steps:
                if BacktestEngine._has_stateful_pipeline_steps(t):
                    return True
            return False

        cls_name = pipe.__class__.__name__
        if cls_name in {"RollingTransform", "ExpandingTransform"}:
            return False
        if cls_name in {"SKLearnWrapper", "R2PCA", "IPCA", "RandomFourierFeaturesRidge", "StatisticalJumpModel"}:
            return True
        if getattr(pipe, "window_type", None) == "fixed" and getattr(pipe, "axis", "ts") == "ts":
            return True
        sub_t = getattr(pipe, "_transformer", None)
        if sub_t is not None and BacktestEngine._has_stateful_pipeline_steps(sub_t):
            return True
        return False

    @staticmethod
    def _collect_target_horizons(pipe) -> Dict[str, int]:
        """Collects `{target_col: max_forward_horizon}` across supervised/fixed-IC steps whose `fit()` consumes `target_col`."""
        horizons: Dict[str, int] = {}

        def _visit(node) -> None:
            if node is None:
                return
            if hasattr(node, "steps") and isinstance(node.steps, list):
                for _, step_t in node.steps:
                    _visit(step_t)
                return
            # Rolling/Expanding wrappers handle window slicing themselves
            if node.__class__.__name__ in {"RollingTransform", "ExpandingTransform"}:
                return
            sub_t = getattr(node, "_transformer", None)
            if sub_t is not None:
                _visit(sub_t)

            t_col = getattr(node, "target_col", None)
            if isinstance(t_col, str) and t_col:
                cls_name = node.__class__.__name__
                if cls_name == "OptimalICFactorCombiner" and getattr(node, "window_type", None) != "fixed":
                    return
                raw_h = getattr(node, "horizon", 0)
                h = int(raw_h) if raw_h is not None else 0
                if h > 0:
                    horizons[t_col] = max(horizons.get(t_col, 0), h)

        _visit(pipe)
        return horizons

    @staticmethod
    def _split_execution_and_funding_models(cost_model):
        """Separates execution (trade) cost models from per-bar FundingCostModel holding models."""
        from factorlab.portfolio.cost_models.funding import FundingCostModel
        from factorlab.portfolio.cost_models.market_impact import CompositeCostModel

        exec_models = []
        fund_models = []

        def _collect(m):
            if m is None:
                return
            if isinstance(m, FundingCostModel):
                fund_models.append(m)
            elif isinstance(m, CompositeCostModel):
                for sub in m.models:
                    _collect(sub)
            elif isinstance(m, (list, tuple)):
                for sub in m:
                    _collect(sub)
            else:
                exec_models.append(m)

        _collect(cost_model)
        return exec_models, fund_models

    def _compute_causal_expanding_pipeline(self, pipe) -> pd.DataFrame:
        """Causal expanding-prefix pipeline evaluation when optimizer window_size < 2 or warmup fit fails."""
        is_mi = isinstance(self.data.index, pd.MultiIndex)
        lvl0 = self.data.index.get_level_values(0) if is_mi else self.data.index
        all_dates = lvl0.unique().sort_values()
        target_horizons = self._collect_target_horizons(pipe)
        causal_slices = []
        for idx_d, dt in enumerate(all_dates):
            prefix_mask = lvl0 <= dt
            raw_prefix_df = self.data.loc[prefix_mask]
            fit_prefix_df = raw_prefix_df
            if target_horizons:
                cols_to_purge = [tc for tc, h in target_horizons.items() if h > 0 and tc in raw_prefix_df.columns]
                if cols_to_purge:
                    fit_prefix_df = raw_prefix_df.copy()
                    p_lvl0 = fit_prefix_df.index.get_level_values(0) if is_mi else fit_prefix_df.index
                    for tc in cols_to_purge:
                        h = target_horizons[tc]
                        purge_dates = all_dates[max(0, idx_d + 1 - h) : idx_d + 1]
                        fit_prefix_df.loc[p_lvl0.isin(purge_dates), tc] = np.nan
            try:
                pipe.fit(fit_prefix_df)
                out_prefix = pipe.transform(raw_prefix_df)
                out_lvl0 = out_prefix.index.get_level_values(0) if is_mi else out_prefix.index
                out_curr = out_prefix.loc[out_lvl0 == dt]
                if out_curr.empty:
                    curr_raw = self.data.loc[lvl0 == dt].copy()
                    curr_raw["signal"] = np.nan
                    causal_slices.append(curr_raw)
                else:
                    causal_slices.append(out_curr)
            except ValueError:
                curr_raw = self.data.loc[lvl0 == dt].copy()
                curr_raw["signal"] = np.nan
                causal_slices.append(curr_raw)
        return pd.concat(causal_slices, axis=0).reindex(self.data.index)

    def _compute_pipeline(self) -> pd.DataFrame:
        if self.verbose:
            print("--- Computing data pipeline... ---")
        pipe = self.config.data_pipeline
        if hasattr(pipe, "fit") and hasattr(pipe, "transform"):
            if not self._has_stateful_pipeline_steps(pipe):
                self.pipeline = pipe.fit_transform(self.data)
            else:
                opt_win = int(getattr(self.config.optimizer, "window_size", 1))
                is_mi = isinstance(self.data.index, pd.MultiIndex)
                lvl0 = self.data.index.get_level_values(0) if is_mi else self.data.index
                all_dates = lvl0.unique().sort_values()
                target_horizons = self._collect_target_horizons(pipe)
                if len(all_dates) > opt_win >= 2:
                    warmup_df = self.data.loc[lvl0.isin(all_dates[:opt_win])]
                    if target_horizons:
                        cols_to_purge = [tc for tc, h in target_horizons.items() if h > 0 and tc in warmup_df.columns]
                        if cols_to_purge:
                            warmup_df = warmup_df.copy()
                            w_lvl0 = warmup_df.index.get_level_values(0) if is_mi else warmup_df.index
                            for tc in cols_to_purge:
                                h = target_horizons[tc]
                                purge_dates = all_dates[max(0, opt_win - h) : opt_win]
                                warmup_df.loc[w_lvl0.isin(purge_dates), tc] = np.nan
                    try:
                        pipe.fit(warmup_df)
                        self.pipeline = pipe.transform(self.data)
                    except ValueError:
                        self.pipeline = self._compute_causal_expanding_pipeline(pipe)
                elif len(all_dates) >= 2:
                    self.pipeline = self._compute_causal_expanding_pipeline(pipe)
                else:
                    self.pipeline = pipe.fit_transform(self.data)
        else:
            self.pipeline = pipe.fit_transform(self.data)
        if self.verbose:
            print("--- Data pipeline complete. ---\n")
        return self.pipeline

    def _validate_pipeline(self) -> None:
        required_columns = {"signal", "ret", "close"}
        if not required_columns.issubset(self.pipeline.columns):
            missing = required_columns - set(self.pipeline.columns)
            raise ValueError(f"Pipeline output is missing required columns: {missing}")

    def _extract_features(self) -> None:
        is_mi = isinstance(self.pipeline.index, pd.MultiIndex)
        if is_mi:
            self.signals = self.pipeline["signal"].unstack().sort_index()
            self.returns = self.pipeline["ret"].unstack().sort_index()
            self.prices = self.pipeline["close"].unstack().sort_index()
        else:
            asset_col = getattr(self.pipeline, "name", None) or "asset"
            idx_sorted = self.pipeline.index.sort_values()
            self.signals = self.pipeline.loc[idx_sorted, ["signal"]].rename(columns={"signal": asset_col})
            self.returns = self.pipeline.loc[idx_sorted, ["ret"]].rename(columns={"ret": asset_col})
            self.prices = self.pipeline.loc[idx_sorted, ["close"]].rename(columns={"close": asset_col})

        self._has_pipeline_funding = (
            "funding_rate" in self.pipeline.columns
            and bool(self.pipeline["funding_rate"].replace([np.inf, -np.inf], np.nan).notna().any())
        )

        if self._has_pipeline_funding:
            raw_fund = (
                self.pipeline["funding_rate"].unstack().sort_index()
                if is_mi
                else self.pipeline.loc[self.returns.index, ["funding_rate"]].rename(columns={"funding_rate": self.returns.columns[0]})
            )
            self.funding_rate = raw_fund.reindex_like(self.returns).fillna(0.0)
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
        self.target_weights_df = pd.DataFrame(index=self.dates, columns=self.assets, dtype=float)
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
        exec_models, fund_models = self._split_execution_and_funding_models(self.config.cost_model)

        freq_raw = getattr(self.config, "rebal_freq", "daily")
        is_period_end_freq = (
            isinstance(freq_raw, str)
            and freq_raw.strip().lower() in {"month_end", "monthly", "m", "me", "1m", "quarter_end", "quarterly", "q", "qe", "1q"}
        )

        for i, date_t in enumerate(trading_dates, start=min_start_index):
            date_t_minus_1 = self.dates[i - 1]
            signal_series = self.signals.loc[date_t_minus_1]
            prev_prices = self.prices.loc[date_t_minus_1]
            prev_mv = self.market_value

            if self.market_value <= 1e-12:
                self.current_weights = pd.Series(0.0, index=self.assets, dtype=float)
                self.account_value.loc[date_t] = 0.0
                self.weights.loc[date_t] = self.current_weights
                self.target_weights_df.loc[date_t] = self.current_weights
                self.portfolio_return.loc[date_t] = 0.0
                self.gross_return.loc[date_t] = 0.0
                self.pnl.loc[date_t] = 0.0
                self.funding_pnl.loc[date_t] = 0.0
                self.costs.loc[date_t] = 0.0
                self.turnover.loc[date_t] = 0.0
                continue

            # Step 1: Rebalance decision (if optimizer/rebalance fails, carry held weights forward so market P&L still accrues!)
            target_weights = self.current_weights.copy()
            execution_cost = 0.0
            daily_to = 0.0
            try:
                fit_start_index = i - min_start_index
                lookback_returns = self.returns.loc[self.dates[fit_start_index] : date_t_minus_1]
                sched_date = date_t_minus_1 if is_period_end_freq else date_t

                if (i == min_start_index) or rebalancer.is_rebalance_day(sched_date, self.dates):
                    for em in exec_models:
                        if hasattr(em, "update_market_state"):
                            em.update_market_state(date=date_t_minus_1)

                    prev_rets = self.returns.loc[date_t_minus_1]
                    # Freeze held positions that have missing/untradable execution prices on date_t_minus_1
                    frozen_mask = prev_prices.isna() & (self.current_weights.abs() > 1e-12)
                    frozen_weights = self.current_weights.loc[frozen_mask]
                    tradable_mask = (
                        prev_prices.notna()
                        & signal_series.notna()
                        & (prev_rets.notna() if prev_rets.notna().any() else True)
                    )
                    tradable_cols = self.assets[tradable_mask]

                    if len(tradable_cols) == 0:
                        target_weights = pd.Series(0.0, index=self.assets, dtype=float)
                        if frozen_mask.any():
                            target_weights.loc[frozen_mask] = frozen_weights
                    else:
                        active_lookback = lookback_returns[tradable_cols]
                        active_signals = signal_series.reindex(tradable_cols)
                        active_curr_w = self.current_weights.reindex(tradable_cols).fillna(0.0)
                        self.config.optimizer.fit(active_lookback)
                        raw_tw = self.config.optimizer.transform(active_signals, active_curr_w)
                        target_weights = (
                            raw_tw.reindex(self.assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
                        )
                        if frozen_mask.any():
                            avail_scale = max(0.0, 1.0 - float(frozen_weights.abs().sum()))
                            target_weights = target_weights * avail_scale
                            target_weights.loc[frozen_mask] = frozen_weights

                    raw_exec_cost = sum(
                        float(
                            m.compute_cost(
                                current_weights=self.current_weights,
                                target_weights=target_weights,
                                prices=prev_prices,
                                portfolio_value=self.market_value,
                            )
                        )
                        for m in exec_models
                    )
                    execution_cost = float(raw_exec_cost) if np.isfinite(float(raw_exec_cost)) else 0.0
                    execution_cost = min(max(execution_cost, 0.0), self.market_value)
                    daily_to = float((target_weights - self.current_weights).abs().sum())
            except Exception as exc:
                if self.verbose:
                    print(f"\nWarning on date {date_t} during rebalance: {exc}. Carrying held weights forward.")
                target_weights = self.current_weights.copy()
                execution_cost = 0.0
                daily_to = 0.0

            # Step 2: Deduct pure execution costs and accrue market + per-bar funding P&L
            mv_after_cost = max(self.market_value - execution_cost, 0.0)
            self.current_weights = target_weights
            self.target_weights_df.loc[date_t] = target_weights

            asset_rets = (
                self.returns.loc[date_t].reindex(self.assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            )
            fund_rates = (
                self.funding_rate.loc[date_t].reindex(self.assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            )

            price_ret = float((self.current_weights * asset_rets).sum())
            col_fund_ret = float((-self.current_weights * fund_rates).sum())
            model_fund_cost = 0.0
            if fund_models and not self._has_pipeline_funding and mv_after_cost > 1e-12:
                for fm in fund_models:
                    if hasattr(fm, "update_market_state"):
                        fm.update_market_state(date=date_t)
                    c_fm = float(fm.compute_cost(self.current_weights, self.current_weights, prev_prices, mv_after_cost))
                    if np.isfinite(c_fm):
                        model_fund_cost += c_fm
            model_fund_ret = (-model_fund_cost / mv_after_cost) if mv_after_cost > 1e-12 else 0.0

            fund_ret = col_fund_ret + model_fund_ret
            gross_ret = price_ret + fund_ret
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
            self.costs.loc[date_t] = execution_cost
            self.turnover.loc[date_t] = daily_to

        self.results["account_value"] = self.account_value.dropna()
        self.results["returns"] = self.portfolio_return.dropna()
        self.results["gross_returns"] = self.gross_return.dropna()
        self.results["pnl"] = self.pnl.dropna()
        self.results["funding_pnl"] = self.funding_pnl.dropna()
        self.results["weights"] = self.weights.dropna(how="all")
        self.results["target_weights"] = self.target_weights_df.dropna(how="all")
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
            "periods": float(len(daily_returns)),
        }
