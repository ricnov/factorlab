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

import warnings
from typing import Dict, List, Optional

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
        signal_lag: int = 0,
        fill: str = "close",
        max_stale_bars: Optional[int] = None,
        delisting_return: float = -0.30,
        tradable_col: str = "tradable",
        max_participation: Optional[float] = None,
        adv_col: str = "adv",
        min_trade_notional: float = 0.0,
        refit_every: Optional[int] = None,
        fit_window: Optional[int] = None,
        strict: bool = False,
        registry=None,
        trial_params: Optional[dict] = None,
    ):
        """
        Parameters (execution realism; all defaults reproduce the original engine behaviour)
        ----------
        signal_lag : int, default 0
            Extra bars between signal observation and trading. 0 trades at the close that produced
            the signal; 1 trades one bar later.
        fill : {"close", "next_open"}, default "close"
            "close" fills at the close of bar t-1. "next_open" fills at the open of bar t: held
            weights earn the overnight return, new weights earn open-to-close. Requires an `open` column.
        max_stale_bars : int, optional
            If set, a held asset whose price has been missing for more than this many consecutive
            bars is written off at `delisting_return` and its proceeds move to cash. If None,
            positions with missing prices stay frozen (and a warning reports them).
        delisting_return : float, default -0.30
            Return applied to a written-off position (Shumway 1997 uses about -30% for
            performance-related delistings).
        tradable_col : str, default "tradable"
            Optional boolean pipeline column with point-in-time universe membership. Assets flagged
            False on the decision bar receive a zero target weight (forced exit).
        max_participation : float, optional
            Caps each trade at this fraction of `adv_col` (dollar average daily volume). The unfilled
            remainder is retried on the next rebalance and reported in `results["unfilled_turnover"]`.
        min_trade_notional : float, default 0.0
            Trades smaller than this dollar amount are skipped (relevant for small accounts).
        refit_every : int, optional
            Walk-forward refit interval (in bars) for stateful pipelines. If None, a stateful
            pipeline is fitted once on the warm-up window (original behaviour).
        fit_window : int, optional
            Rolling fit window in bars for walk-forward refits. None uses an expanding window.
        strict : bool, default False
            If True, any rebalance error raises instead of carrying weights forward.
        registry : factorlab.research.TrialRegistry, optional
            If given, every `run_backtest()` is logged as a trial (id stored in `trial_id_`), so
            Deflated Sharpe, PBO and Romano-Wolf statistics see every configuration you ran.
        trial_params : dict, optional
            Research choices to record with the trial that the engine configuration does not show
            (for example the factor definition or the universe).
        """
        if int(signal_lag) < 0:
            raise ValueError("signal_lag must be >= 0.")
        if fill not in {"close", "next_open"}:
            raise ValueError("fill must be 'close' or 'next_open'.")
        if max_stale_bars is not None and int(max_stale_bars) < 0:
            raise ValueError("max_stale_bars must be >= 0 when specified.")
        if not np.isfinite(float(delisting_return)) or float(delisting_return) < -1.0:
            raise ValueError("delisting_return must be finite and >= -1.0.")
        if max_participation is not None and float(max_participation) <= 0.0:
            raise ValueError("max_participation must be > 0 when specified.")
        if float(min_trade_notional) < 0.0:
            raise ValueError("min_trade_notional must be >= 0.")
        if refit_every is not None and int(refit_every) < 1:
            raise ValueError("refit_every must be >= 1 when specified.")
        if fit_window is not None and int(fit_window) < 2:
            raise ValueError("fit_window must be >= 2 when specified.")
        self.signal_lag = int(signal_lag)
        self.fill = fill
        self.max_stale_bars = None if max_stale_bars is None else int(max_stale_bars)
        self.delisting_return = float(delisting_return)
        self.tradable_col = tradable_col
        self.max_participation = None if max_participation is None else float(max_participation)
        self.adv_col = adv_col
        self.min_trade_notional = float(min_trade_notional)
        self.refit_every = None if refit_every is None else int(refit_every)
        self.fit_window = None if fit_window is None else int(fit_window)
        self.strict = bool(strict)
        self.registry = registry
        self.trial_params = dict(trial_params) if trial_params else None
        self.trial_id_: Optional[str] = None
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

        declared = getattr(pipe, "is_stateful", None)
        if declared is True:
            return True
        if declared is False:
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

    def _compute_walk_forward_pipeline(self, pipe) -> pd.DataFrame:
        """
        Walk-forward evaluation of a stateful pipeline: refit every `refit_every` bars on data strictly
        before the block (expanding, or the last `fit_window` bars), purging the last `horizon` target
        rows of each fit window, then transform the block out of sample.
        """
        is_mi = isinstance(self.data.index, pd.MultiIndex)
        lvl0 = self.data.index.get_level_values(0) if is_mi else self.data.index
        all_dates = lvl0.unique().sort_values()
        n = len(all_dates)
        opt_win = int(getattr(self.config.optimizer, "window_size", 1))
        min_fit = min(max(opt_win, 2), n - 1)
        step = int(self.refit_every)
        target_horizons = self._collect_target_horizons(pipe)
        pieces = []
        self.refit_dates_: List[pd.Timestamp] = []
        for b0 in range(min_fit, n, step):
            b1 = min(b0 + step, n)
            f0 = max(0, b0 - self.fit_window) if self.fit_window is not None else 0
            fit_dates = all_dates[f0:b0]
            fit_df = self.data.loc[lvl0.isin(fit_dates)]
            cols_to_purge = [tc for tc, h in target_horizons.items() if h > 0 and tc in fit_df.columns]
            if cols_to_purge:
                fit_df = fit_df.copy()
                f_lvl0 = fit_df.index.get_level_values(0) if is_mi else fit_df.index
                for tc in cols_to_purge:
                    h = target_horizons[tc]
                    fit_df.loc[f_lvl0.isin(all_dates[max(f0, b0 - h) : b0]), tc] = np.nan
            pipe.fit(fit_df)
            self.refit_dates_.append(all_dates[b0])
            hist = self.data.loc[lvl0 <= all_dates[b1 - 1]]
            out = pipe.transform(hist)
            o_lvl0 = out.index.get_level_values(0) if is_mi else out.index
            if not pieces:
                warm = out.loc[o_lvl0 < all_dates[b0]].copy()
                if "signal" in warm.columns:
                    warm["signal"] = np.nan
                pieces.append(warm)
            pieces.append(out.loc[(o_lvl0 >= all_dates[b0]) & (o_lvl0 <= all_dates[b1 - 1])])
        res = pd.concat(pieces, axis=0)
        return res.loc[~res.index.duplicated(keep="last")].reindex(self.data.index)

    def _compute_pipeline(self) -> pd.DataFrame:
        if self.verbose:
            print("--- Computing data pipeline... ---")
        pipe = self.config.data_pipeline
        if hasattr(pipe, "fit") and hasattr(pipe, "transform"):
            if not self._has_stateful_pipeline_steps(pipe):
                self.pipeline = pipe.fit_transform(self.data)
            elif self.refit_every is not None:
                self.pipeline = self._compute_walk_forward_pipeline(pipe)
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

        def _wide(col: str) -> pd.DataFrame:
            if is_mi:
                return self.pipeline[col].unstack().sort_index().reindex_like(self.returns)
            return self.pipeline.loc[self.returns.index, [col]].rename(columns={col: self.returns.columns[0]})

        self.opens = None
        if self.fill == "next_open":
            if "open" not in self.pipeline.columns:
                raise ValueError("fill='next_open' requires an 'open' column in the pipeline output.")
            self.opens = _wide("open").astype(float).replace([np.inf, -np.inf], np.nan)
        self.adv = None
        if self.max_participation is not None:
            if self.adv_col not in self.pipeline.columns:
                raise ValueError(f"max_participation requires a '{self.adv_col}' column (dollar ADV) in the pipeline output.")
            self.adv = _wide(self.adv_col).astype(float).replace([np.inf, -np.inf], np.nan)
        self.tradable = None
        if self.tradable_col and self.tradable_col in self.pipeline.columns:
            raw_tr = _wide(self.tradable_col)
            self.tradable = raw_tr.where(raw_tr.notna(), False).astype(bool)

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

    def _apply_trade_limits(self, target_weights: pd.Series, date_ref: pd.Timestamp) -> tuple:
        """Applies ADV participation caps and the minimum trade size. Returns (weights, unfilled_turnover)."""
        delta = (target_weights - self.current_weights).astype(float)
        wanted = delta.copy()
        if self.max_participation is not None and self.adv is not None and self.market_value > 1e-12:
            adv_row = self.adv.loc[date_ref].reindex(self.assets)
            max_dw = (self.max_participation * adv_row / self.market_value).where(adv_row.notna(), np.inf)
            delta = delta.clip(lower=-max_dw, upper=max_dw)
        if self.min_trade_notional > 0.0:
            small = (delta.abs() * self.market_value) < self.min_trade_notional
            delta = delta.where(~small, 0.0)
        return self.current_weights + delta, float((wanted - delta).abs().sum())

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

        # Consecutive missing-price streak per asset (causal: streak at t uses prices <= t)
        px_na = self.prices.reindex(self.dates).isna()
        grp = (~px_na).cumsum()
        stale_streak = pd.DataFrame(
            {c: px_na[c].astype(int).groupby(grp[c]).cumsum() for c in px_na.columns}, index=px_na.index
        ).reindex(columns=self.assets)

        self.frozen_weight = pd.Series(np.nan, index=self.dates, dtype=float)
        self.unfilled_turnover = pd.Series(np.nan, index=self.dates, dtype=float)
        failures: Dict[pd.Timestamp, str] = {}
        opt_warnings: Dict[pd.Timestamp, str] = {}
        delistings: List[dict] = []
        n_rebalances = 0
        max_frozen_streak = 0

        for i, date_t in enumerate(trading_dates, start=min_start_index):
            date_t_minus_1 = self.dates[i - 1]
            sig_pos = i - 1 - self.signal_lag
            signal_series = (
                self.signals.loc[self.dates[sig_pos]]
                if sig_pos >= 0
                else pd.Series(np.nan, index=self.assets, dtype=float)
            )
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
                self.frozen_weight.loc[date_t] = 0.0
                self.unfilled_turnover.loc[date_t] = 0.0
                continue

            # Step 0: split the bar return into the part earned before the fill and the part earned after it
            bar_rets = (
                self.returns.loc[date_t].reindex(self.assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
            )
            if self.fill == "next_open":
                open_t = self.opens.loc[date_t].reindex(self.assets)
                close_t = self.prices.loc[date_t].reindex(self.assets)
                intraday = (close_t / open_t.where(open_t > 0.0) - 1.0).replace([np.inf, -np.inf], np.nan)
                post_rets = intraday.where((1.0 + intraday) > 1e-12).fillna(0.0)
                pre_rets = ((1.0 + bar_rets) / (1.0 + post_rets) - 1.0).fillna(0.0)
                exec_prices = open_t
            else:
                pre_rets = pd.Series(0.0, index=self.assets, dtype=float)
                post_rets = bar_rets
                exec_prices = prev_prices

            # Written-off (delisted) positions: missing price for more than `max_stale_bars` bars
            streak_prev = stale_streak.loc[date_t_minus_1]
            held = self.current_weights.abs() > 1e-12
            if held.any():
                max_frozen_streak = max(max_frozen_streak, int(streak_prev[held].max()))
            self.frozen_weight.loc[date_t] = float(self.current_weights[held & (streak_prev > 0)].abs().sum())
            write_off = pd.Series(False, index=self.assets)
            if self.max_stale_bars is not None:
                write_off = held & (streak_prev > self.max_stale_bars)
                if write_off.any():
                    pre_rets = pre_rets.where(~write_off, 0.0)
                    post_rets = post_rets.where(~write_off, self.delisting_return)
                    for a_name in self.assets[write_off.to_numpy()]:
                        delistings.append(
                            {"date": date_t, "asset": a_name, "weight": float(self.current_weights[a_name]),
                             "return": self.delisting_return}
                        )

            # Step 0b: pre-fill drift (overnight return when filling at the next open)
            pre_gross = float((self.current_weights * pre_rets).sum())
            if pre_gross != 0.0:
                pre_denom = 1.0 + pre_gross
                self.market_value = max(self.market_value * pre_denom, 0.0)
                if pre_denom > 1e-12 and self.market_value > 1e-12:
                    self.current_weights = (self.current_weights * (1.0 + pre_rets)) / pre_denom
                else:
                    self.current_weights = pd.Series(0.0, index=self.assets, dtype=float)

            # Step 1: Rebalance decision (if optimizer/rebalance fails, carry held weights forward so market P&L still accrues!)
            target_weights = self.current_weights.copy()
            execution_cost = 0.0
            daily_to = 0.0
            unfilled = 0.0
            try:
                fit_start_index = i - min_start_index
                lookback_returns = self.returns.loc[self.dates[fit_start_index] : date_t_minus_1]
                sched_date = date_t_minus_1 if is_period_end_freq else date_t

                if self.market_value > 1e-12 and ((i == min_start_index) or rebalancer.is_rebalance_day(sched_date, self.dates)):
                    n_rebalances += 1
                    for em in exec_models:
                        if hasattr(em, "update_market_state"):
                            em.update_market_state(date=date_t_minus_1)

                    prev_rets = self.returns.loc[date_t_minus_1]
                    # Freeze held positions that have missing/untradable execution prices
                    frozen_mask = exec_prices.isna() & (self.current_weights.abs() > 1e-12)
                    frozen_weights = self.current_weights.loc[frozen_mask]
                    tradable_mask = (
                        exec_prices.notna()
                        & prev_prices.notna()
                        & signal_series.notna()
                        & (prev_rets.notna() if prev_rets.notna().any() else True)
                    )
                    if self.tradable is not None:
                        tradable_mask = tradable_mask & self.tradable.loc[date_t_minus_1].reindex(self.assets).fillna(False)
                    tradable_cols = self.assets[tradable_mask]

                    if len(tradable_cols) == 0:
                        target_weights = pd.Series(0.0, index=self.assets, dtype=float)
                        if frozen_mask.any():
                            target_weights.loc[frozen_mask] = frozen_weights
                    else:
                        active_lookback = lookback_returns[tradable_cols]
                        active_signals = signal_series.reindex(tradable_cols)
                        active_curr_w = self.current_weights.reindex(tradable_cols).fillna(0.0)
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            self.config.optimizer.fit(active_lookback)
                            raw_tw = self.config.optimizer.transform(active_signals, active_curr_w)
                        if caught:
                            opt_warnings[date_t] = " | ".join(str(w.message) for w in caught)
                            for w in caught:
                                warnings.warn(w.message, w.category, stacklevel=2)
                        target_weights = (
                            raw_tw.reindex(self.assets).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
                        )
                        if frozen_mask.any():
                            avail_scale = max(0.0, 1.0 - float(frozen_weights.abs().sum()))
                            target_weights = target_weights * avail_scale
                            target_weights.loc[frozen_mask] = frozen_weights

                    if self.max_participation is not None or self.min_trade_notional > 0.0:
                        target_weights, unfilled = self._apply_trade_limits(target_weights, date_t_minus_1)

                    raw_exec_cost = sum(
                        float(
                            m.compute_cost(
                                current_weights=self.current_weights,
                                target_weights=target_weights,
                                prices=exec_prices,
                                portfolio_value=self.market_value,
                            )
                        )
                        for m in exec_models
                    )
                    if not np.isfinite(float(raw_exec_cost)):
                        raise FloatingPointError(f"Non-finite execution cost ({raw_exec_cost}).")
                    execution_cost = min(max(float(raw_exec_cost), 0.0), self.market_value)
                    daily_to = float((target_weights - self.current_weights).abs().sum())
            except Exception as exc:
                if self.strict:
                    raise
                failures[date_t] = f"{type(exc).__name__}: {exc}"
                if self.verbose:
                    print(f"\nWarning on date {date_t} during rebalance: {exc}. Carrying held weights forward.")
                target_weights = self.current_weights.copy()
                execution_cost = 0.0
                daily_to = 0.0
                unfilled = 0.0

            # Step 2: Deduct pure execution costs and accrue market + per-bar funding P&L
            mv_after_cost = max(self.market_value - execution_cost, 0.0)
            self.current_weights = target_weights
            self.target_weights_df.loc[date_t] = target_weights

            asset_rets = post_rets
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
            post_gross = price_ret + fund_ret
            gross_ret = (1.0 + pre_gross) * (1.0 + post_gross) - 1.0
            trading_pnl = mv_after_cost * post_gross
            fund_dollar = mv_after_cost * fund_ret

            self.market_value = max(mv_after_cost + trading_pnl, 0.0)
            net_pnl = self.market_value - prev_mv
            net_ret = (self.market_value / prev_mv - 1.0) if prev_mv > 1e-12 else 0.0

            denom = 1.0 + post_gross
            if denom > 1e-12 and self.market_value > 1e-12:
                self.current_weights = (self.current_weights * (1.0 + asset_rets)) / denom
            else:
                self.current_weights = pd.Series(0.0, index=self.assets, dtype=float)
            if write_off.any():
                # Residual value of written-off positions is realised as cash
                self.current_weights = self.current_weights.where(~write_off, 0.0)

            self.portfolio_return.loc[date_t] = net_ret
            self.gross_return.loc[date_t] = gross_ret
            self.pnl.loc[date_t] = net_pnl
            self.funding_pnl.loc[date_t] = fund_dollar
            self.account_value.loc[date_t] = self.market_value
            self.weights.loc[date_t] = self.current_weights
            self.costs.loc[date_t] = execution_cost
            self.turnover.loc[date_t] = daily_to
            self.unfilled_turnover.loc[date_t] = unfilled

        self.results["account_value"] = self.account_value.dropna()
        self.results["returns"] = self.portfolio_return.dropna()
        self.results["gross_returns"] = self.gross_return.dropna()
        self.results["pnl"] = self.pnl.dropna()
        self.results["funding_pnl"] = self.funding_pnl.dropna()
        self.results["weights"] = self.weights.dropna(how="all")
        self.results["target_weights"] = self.target_weights_df.dropna(how="all")
        self.results["t-costs"] = self.costs.dropna()
        self.results["turnover"] = self.turnover.dropna()
        self.results["frozen_weight"] = self.frozen_weight.dropna()
        self.results["unfilled_turnover"] = self.unfilled_turnover.dropna()
        self.results["rebalance_failures"] = pd.Series(failures, dtype=object, name="rebalance_failures")
        self.results["optimizer_warnings"] = pd.Series(opt_warnings, dtype=object, name="optimizer_warnings")
        self.results["delistings"] = pd.DataFrame(delistings, columns=["date", "asset", "weight", "return"])
        self.n_rebalances_ = n_rebalances

        if failures:
            warnings.warn(
                f"BacktestEngine: {len(failures)} of {n_rebalances} rebalances failed and carried weights forward "
                f"at zero cost. See results['rebalance_failures'] or pass strict=True.",
                RuntimeWarning,
                stacklevel=2,
            )
        if self.max_stale_bars is None and max_frozen_streak > 5:
            warnings.warn(
                f"BacktestEngine: a held position had no price for {max_frozen_streak} consecutive bars and stayed "
                f"frozen at a 0% return. Set max_stale_bars (and delisting_return) to write off delisted assets.",
                RuntimeWarning,
                stacklevel=2,
            )

        self.gross_exposure = self.results["weights"].abs().sum(axis=1)
        self.net_exposure = self.results["weights"].sum(axis=1)
        if self.registry is not None:
            self.trial_id_ = self.registry.log_backtest(self, params=self.trial_params)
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

    def run_cpcv(
        self,
        n_splits: int = 6,
        n_test_splits: int = 2,
        embargo_pct: float = 0.01,
        purge_bars: Optional[int] = None,
        log: Optional[str] = "median",
        n_jobs: int = 1,
        keep_results: bool = False,
    ):
        """
        Combinatorial Purged Cross-Validation of the whole strategy (Lopez de Prado 2018, ch. 12).

        The dates are cut into `n_splits` groups. For every combination of `n_test_splits` test groups the
        fitted steps of the data pipeline are trained on the remaining groups (purged and embargoed) and
        produce signals for the test groups. The out-of-sample signals are stitched into
        `(n_test_splits / n_splits) * C(n_splits, n_test_splits)` complete histories, and each one is run
        through the full simulation with this engine's optimizer, costs and execution options. The
        result is a distribution of out-of-sample Sharpe ratios instead of the single path of
        `run_backtest()`.

        Parameters
        ----------
        n_splits, n_test_splits : int, default 6 and 2
            Number of date groups and of test groups per split. The defaults give 15 fits and 5 paths;
            10 and 2 give 45 fits and 9 paths.
        embargo_pct : float, default 0.01
            Share of the dates dropped from training after each test group, on top of the purge.
        purge_bars : int, optional
            Bars dropped from training on each side of every test group. Default: the longest label
            horizon declared in the pipeline (at least 1) + `signal_lag` + the bars between two
            rebalances - 1, so that no training label overlaps the period in which test-group signals
            earn their P&L.
        log : {"median", "all", None}, default "median"
            What to record when the engine has a `registry`. "median" logs one trial, the path with the
            median Sharpe ratio, so one configuration counts as one trial in the Deflated Sharpe Ratio.
            "all" logs every path as its own trial. None logs nothing.
        n_jobs : int, default 1
            Worker processes (joblib) for the fits and the path simulations.
        keep_results : bool, default False
            Keep the full `run_backtest()` output (weights, costs, diagnostics) and the stitched
            out-of-sample signals of every path in `result.path_results`.

        Returns
        -------
        factorlab.backtesting.cpcv.CPCVResult, also stored in `self.cpcv_`. `result.paths` holds the net
        returns of every path, `result.path_stats` their statistics and `result.summary()` the
        distribution of the path Sharpe ratios.

        Notes
        -----
        - `self.results` is not touched; `refit_every` and `fit_window` are ignored.
        - A pipeline without fitted steps has nothing to cross-validate: the single `run_backtest()`
          path is returned with a warning.
        - Paths share data and overlapping training sets, so the spread of their Sharpe ratios measures
          sensitivity to the training sample and is not a standard error. Models are also trained on
          data after the test period: use CPCV to compare and tune strategies, and a walk-forward run
          (`refit_every`) to report what was achievable in real time.
        """
        from factorlab.backtesting.cpcv import run_strategy_cpcv

        self.cpcv_ = run_strategy_cpcv(
            self,
            n_splits=n_splits,
            n_test_splits=n_test_splits,
            embargo_pct=embargo_pct,
            purge_bars=purge_bars,
            log=log,
            n_jobs=n_jobs,
            keep_results=keep_results,
        )
        return self.cpcv_
