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
        holiday_hold_bars: int = 0,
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
            Purchases wait for sales that are cut short: see `min_trade_notional`.
        min_trade_notional : float, default 0.0
            Trades smaller than this dollar amount are skipped (relevant for small accounts). When a limit
            cuts or skips a sale, the trades that open or enlarge positions are cut in proportion, so that
            gross exposure does not exceed both the held and the target portfolio; the smallest of them are
            left out until the others are at least this large.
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
        holiday_hold_bars : int, default 0
            For multi-exchange panels (e.g. Eurozone, use 3): hold existing positions unchanged across
            missing observation bars of up to this length under `fill="next_open"` or `signal_lag >= 1`
            rather than liquidating on a single-exchange holiday.
        """
        if int(signal_lag) < 0:
            raise ValueError("signal_lag must be >= 0.")
        if int(holiday_hold_bars) < 0:
            raise ValueError("holiday_hold_bars must be >= 0.")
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
        self.holiday_hold_bars = int(holiday_hold_bars)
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
        """Collects `{target_col: max_forward_horizon}` across Target producers and supervised/fixed-IC consumers."""
        horizons: Dict[str, int] = {}
        produced_horizons: Dict[str, int] = {}
        consumed_cols: set = set()

        def _visit(node) -> None:
            if node is None:
                return
            if hasattr(node, "steps") and isinstance(node.steps, list):
                for _, step_t in node.steps:
                    _visit(step_t)
                return
            for attr_name in ("_transformer", "base_transform"):
                sub_t = getattr(node, attr_name, None)
                if sub_t is not None and sub_t is not node:
                    _visit(sub_t)

            # Record horizons of Target steps that produce forward-looking labels
            out_col = getattr(node, "output_col", None)
            if isinstance(out_col, str) and out_col and getattr(node, "target_id", None) is not None:
                t_h = 0
                for h_attr in ("horizon", "max_holding"):
                    raw_th = getattr(node, h_attr, None)
                    if isinstance(raw_th, (int, np.integer)) and not isinstance(raw_th, bool) and int(raw_th) > 0:
                        t_h = max(t_h, int(raw_th))
                if t_h > 0:
                    produced_horizons[out_col] = max(produced_horizons.get(out_col, 0), t_h)

            # Rolling/Expanding wrappers handle window slicing themselves
            if node.__class__.__name__ in {"RollingTransform", "ExpandingTransform"}:
                return

            t_col = getattr(node, "target_col", None)
            if isinstance(t_col, str) and t_col:
                cls_name = node.__class__.__name__
                if cls_name == "OptimalICFactorCombiner" and getattr(node, "window_type", None) != "fixed":
                    return
                consumed_cols.add(t_col)
                raw_h = getattr(node, "horizon", 0)
                h = int(raw_h) if raw_h is not None else 0
                if h > 0:
                    horizons[t_col] = max(horizons.get(t_col, 0), h)

        _visit(pipe)
        for col in consumed_cols:
            if col in produced_horizons:
                horizons[col] = max(horizons.get(col, 0), produced_horizons[col])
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
        self._has_pipeline_funding = (
            "funding_rate" in self.pipeline.columns
            and bool(self.pipeline["funding_rate"].replace([np.inf, -np.inf], np.nan).notna().any())
        )

        wide_all = None
        if is_mi:
            # One shared unstack for the columns the engine only reads bar by bar (several times faster than
            # one unstack per column). Returns keep their own unstack: optimizers receive slices of this frame,
            # and a frame cut out of a wider block has a different memory layout, which can change the last
            # bits of a covariance estimate.
            wide_cols = ["signal", "close"]
            if self._has_pipeline_funding:
                wide_cols.append("funding_rate")
            if self.fill == "next_open" and "open" in self.pipeline.columns:
                wide_cols.append("open")
            if self.max_participation is not None and self.adv_col in self.pipeline.columns:
                wide_cols.append(self.adv_col)
            if self.tradable_col and self.tradable_col in self.pipeline.columns:
                wide_cols.append(self.tradable_col)
            wide_all = self.pipeline[list(dict.fromkeys(wide_cols))].unstack().sort_index()
            self.signals = wide_all["signal"]
            self.returns = self.pipeline["ret"].unstack().sort_index()
            self.prices = wide_all["close"]
        else:
            asset_col = getattr(self.pipeline, "name", None) or "asset"
            idx_sorted = self.pipeline.index.sort_values()
            self.signals = self.pipeline.loc[idx_sorted, ["signal"]].rename(columns={"signal": asset_col})
            self.returns = self.pipeline.loc[idx_sorted, ["ret"]].rename(columns={"ret": asset_col})
            self.prices = self.pipeline.loc[idx_sorted, ["close"]].rename(columns={"close": asset_col})

        if self._has_pipeline_funding:
            raw_fund = (
                wide_all["funding_rate"]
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
                return wide_all[col].reindex_like(self.returns)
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
        self._tradable_explicit_false = None
        if self.tradable_col and self.tradable_col in self.pipeline.columns:
            raw_tr = _wide(self.tradable_col)
            self.tradable = raw_tr.where(raw_tr.notna(), False).astype(bool)
            self._tradable_explicit_false = raw_tr.notna() & (~self.tradable)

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

    @staticmethod
    def _skipna_sum(values: np.ndarray) -> float:
        """Sum that skips NaN exactly like `pd.Series.sum()` (same summation order when nothing is missing)."""
        total = float(values.sum())
        if total != total:
            total = float(np.where(np.isnan(values), 0.0, values).sum())
        return total

    def _aligned(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Reindexes a wide frame to `self.dates` x `self.assets` (a no-op for the usual pipeline output)."""
        if not frame.index.equals(self.dates):
            frame = frame.reindex(self.dates)
        if not frame.columns.equals(self.assets):
            frame = frame.reindex(columns=self.assets)
        return frame

    def _float_matrix(self, frame: pd.DataFrame) -> np.ndarray:
        """(n_dates, n_assets) float array of a wide frame; missing values become NaN, +/-inf is kept."""
        return self._aligned(frame).to_numpy(dtype=float, na_value=np.nan)

    def _apply_trade_limits(
        self, target: np.ndarray, current: np.ndarray, adv_row: Optional[np.ndarray], market_value: float
    ) -> tuple:
        """
        Applies ADV participation caps and the minimum trade size. Returns (weights, unfilled_turnover).

        A sale that is cut short or skipped does not bring the money for the purchases of the same day. What opens or enlarges a
        position is then cut in proportion, so that gross exposure does not exceed both the held and the target portfolio. With a
        minimum trade size the smallest of these trades are left out until the others, sharing the money, are large enough.
        """
        delta = target - current
        wanted = delta
        if self.max_participation is not None and adv_row is not None and market_value > 1e-12:
            max_dw = np.where(np.isnan(adv_row), np.inf, self.max_participation * adv_row / market_value)
            # Same two-step clip as `pd.Series.clip(lower=-max_dw, upper=max_dw)`: both bounds test the unclipped
            # trade, which only matters when a negative ADV makes the lower bound exceed the upper one.
            capped = np.where((delta >= -max_dw) | np.isnan(delta), delta, -max_dw)
            delta = np.where((wanted <= max_dw) | np.isnan(capped), capped, max_dw)
        if self.min_trade_notional > 0.0:
            small = (np.abs(delta) * market_value) < self.min_trade_notional
            delta = np.where(small, 0.0, delta)
        weights = current + delta
        over = np.nansum(np.abs(weights)) - max(np.nansum(np.abs(target)), np.nansum(np.abs(current)))
        if over > 1e-9:
            kept = np.where(weights * current > 0.0, np.minimum(np.abs(weights), np.abs(current)), 0.0)
            opened = np.where(np.isnan(weights), 0.0, np.abs(weights) - kept)
            # A position too small to be closed by an order of its own stays when the trade to the other side is left out.
            stuck = (weights * current < 0.0) & (np.abs(current) * market_value < self.min_trade_notional)
            room = max(np.nansum(np.abs(target)), np.nansum(np.abs(current))) - kept.sum() - np.abs(current[stuck]).sum()
            order = np.argsort(-opened, kind="stable")
            ranked = opened[order]
            share = np.minimum(1.0, room / np.cumsum(ranked))
            n = int(((ranked > 0.0) & (ranked * share * market_value >= self.min_trade_notional)).sum())
            cut = opened.copy()
            if n > 0:
                cut[order[:n]] = ranked[:n] * (1.0 - share[n - 1])
            delta = delta - np.sign(weights) * cut
            if self.min_trade_notional > 0.0:
                delta = np.where((cut > 0.0) & (np.abs(delta) * market_value < self.min_trade_notional), 0.0, delta)
            weights = current + delta
        return weights, self._skipna_sum(np.abs(wanted - delta))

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

        rebalancer = Rebalancer(self.config)
        exec_models, fund_models = self._split_execution_and_funding_models(self.config.cost_model)

        freq_raw = getattr(self.config, "rebal_freq", "daily")
        is_period_end_freq = (
            isinstance(freq_raw, str)
            and freq_raw.strip().lower()
            in {
                "month_end", "monthly", "m", "me", "1m",
                "quarter_end", "quarterly", "q", "qe", "1q",
                "year_end", "yearly", "annual", "y", "ye", "1y",
            }
        )

        # ------------------------------------------------------------------------------------------
        # The bar loop runs on NumPy arrays: every per-bar input is extracted once into an
        # (n_dates, n_assets) matrix and portfolio state lives in plain arrays / floats. pandas objects
        # are only built on rebalance bars, for the optimizer and the cost models.
        # ------------------------------------------------------------------------------------------
        dates = self.dates
        assets = self.assets
        n_dates, n_assets = len(dates), len(assets)
        date_list = list(dates)
        next_open = self.fill == "next_open"

        prices_wide = self._aligned(self.prices)
        px_isna = prices_wide.isna().to_numpy()
        px_notna = ~px_isna
        ret_notna = self._aligned(self.returns).notna().to_numpy()
        ret_any_notna = ret_notna.any(axis=1)
        sig_notna = self._aligned(self.signals).notna().to_numpy()
        raw_rets = self._float_matrix(self.returns)
        bar_rets_m = np.where(np.isfinite(raw_rets), raw_rets, 0.0)
        del raw_rets
        fund_m = None
        if self._has_pipeline_funding:
            raw_fund = self._float_matrix(self.funding_rate)
            fund_m = np.where(np.isfinite(raw_fund), raw_fund, 0.0)
            del raw_fund
        zero_row = np.zeros(n_assets, dtype=float)
        adv_m = self._float_matrix(self.adv) if self.adv is not None else None
        tradable_m = self._aligned(self.tradable).to_numpy(dtype=bool) if self.tradable is not None else None
        tradable_false_m = (
            self._aligned(self._tradable_explicit_false).to_numpy(dtype=bool)
            if self._tradable_explicit_false is not None
            else None
        )

        # Split of each bar return into the part earned before the fill and the part earned after it
        pre_rets_m = None
        post_rets_m = bar_rets_m
        open_isna = None
        if next_open:
            open_m = self._float_matrix(self.opens)
            open_isna = np.isnan(open_m)
            with np.errstate(all="ignore"):
                intraday = self._float_matrix(self.prices) / np.where(open_m > 0.0, open_m, np.nan) - 1.0
                intraday[~np.isfinite(intraday)] = np.nan
                post_rets_m = np.where((1.0 + intraday) > 1e-12, intraday, 0.0)
                pre_rets_m = (1.0 + bar_rets_m) / (1.0 + post_rets_m) - 1.0
                pre_rets_m[np.isnan(pre_rets_m)] = 0.0
            del open_m, intraday

        # Consecutive missing-price streak per asset (causal: streak at t uses prices <= t)
        row_pos = np.arange(n_dates, dtype=np.int32)[:, None]
        last_priced = np.maximum.accumulate(np.where(px_isna, np.int32(-1), row_pos), axis=0)
        stale_streak = np.where(px_isna, row_pos - last_priced, np.int32(0))
        # An optimizer with `hold_fixed` sees the whole market of a day. What a closed exchange lists is taken from the last bar with
        # a price (had a signal) and the last row of the panel (in the universe): its rows may be missing altogether
        plans_ahead = callable(getattr(self.config.optimizer, "hold_fixed", None))
        listed_m = member_m = None
        if plans_ahead:
            cols = np.arange(n_assets)
            listed_m = (last_priced >= 0) & sig_notna[np.maximum(last_priced, 0), cols]
            if tradable_m is not None:
                told = np.maximum.accumulate(np.where(tradable_m | tradable_false_m, row_pos, np.int32(-1)), axis=0)
                member_m = (told >= 0) & tradable_m[np.maximum(told, 0), cols]
                del told
        del last_priced
        stale_any = px_isna.any(axis=1)

        account_value = np.full(n_dates, np.nan)
        portfolio_return = np.full(n_dates, np.nan)
        gross_return = np.full(n_dates, np.nan)
        pnl = np.full(n_dates, np.nan)
        funding_pnl = np.full(n_dates, np.nan)
        costs = np.full(n_dates, np.nan)
        turnover = np.full(n_dates, np.nan)
        frozen_weight = np.full(n_dates, np.nan)
        unfilled_turnover = np.full(n_dates, np.nan)
        weights_m = np.full((n_dates, n_assets), np.nan)
        target_weights_m = np.full((n_dates, n_assets), np.nan)
        account_value[min_start_index - 1] = self.initial_capital

        failures: Dict[pd.Timestamp, str] = {}
        opt_warnings: Dict[pd.Timestamp, str] = {}
        delistings: List[dict] = []
        n_rebalances = 0
        max_frozen_streak = 0
        has_trade_limits = self.max_participation is not None or self.min_trade_notional > 0.0
        skipna_sum = self._skipna_sum

        mv = self.market_value
        w = np.zeros(n_assets, dtype=float)

        try:
            for i in range(min_start_index, n_dates):
                prev = i - 1
                prev_mv = mv

                if mv <= 1e-12:
                    w = np.zeros(n_assets, dtype=float)
                    account_value[i] = 0.0
                    weights_m[i] = 0.0
                    target_weights_m[i] = 0.0
                    portfolio_return[i] = 0.0
                    gross_return[i] = 0.0
                    pnl[i] = 0.0
                    funding_pnl[i] = 0.0
                    costs[i] = 0.0
                    turnover[i] = 0.0
                    frozen_weight[i] = 0.0
                    unfilled_turnover[i] = 0.0
                    continue

                # Step 0: returns earned before the fill (overnight, next-open fills only) and after it
                pre_rets = pre_rets_m[i] if next_open else None
                post_rets = post_rets_m[i]

                # Written-off (delisted) positions: missing price for more than `max_stale_bars` bars
                write_off = None
                frozen_w = 0.0
                if stale_any[prev]:
                    held = np.abs(w) > 1e-12
                    if held.any():
                        streak_prev = stale_streak[prev]
                        max_frozen_streak = max(max_frozen_streak, int(streak_prev[held].max()))
                        frozen_w = skipna_sum(np.abs(w[held & (streak_prev > 0)]))
                        if self.max_stale_bars is not None:
                            stale_out = held & (streak_prev > self.max_stale_bars)
                            if stale_out.any():
                                write_off = stale_out
                                if next_open:
                                    pre_rets = np.where(write_off, 0.0, pre_rets)
                                post_rets = np.where(write_off, self.delisting_return, post_rets)
                                for k in np.flatnonzero(write_off):
                                    delistings.append(
                                        {"date": date_list[i], "asset": assets[k], "weight": float(w[k]),
                                         "return": self.delisting_return}
                                    )
                frozen_weight[i] = frozen_w

                # Step 0b: pre-fill drift (overnight return when filling at the next open)
                pre_gross = 0.0
                if next_open:
                    pre_gross = skipna_sum(w * pre_rets)
                    if pre_gross != 0.0:
                        pre_denom = 1.0 + pre_gross
                        mv = max(mv * pre_denom, 0.0)
                        if pre_denom > 1e-12 and mv > 1e-12:
                            w = (w * (1.0 + pre_rets)) / pre_denom
                        else:
                            w = np.zeros(n_assets, dtype=float)

                # Step 1: Rebalance decision (if optimizer/rebalance fails, carry held weights forward so market P&L still accrues!)
                target = w
                execution_cost = 0.0
                daily_to = 0.0
                unfilled = 0.0
                try:
                    sched_date = date_list[prev] if is_period_end_freq else date_list[i]
                    if mv > 1e-12 and ((i == min_start_index) or rebalancer.is_rebalance_day(sched_date, dates)):
                        n_rebalances += 1
                        date_prev = date_list[prev]
                        for em in exec_models:
                            if hasattr(em, "update_market_state"):
                                em.update_market_state(date=date_prev)

                        # Freeze held positions that have missing/untradable execution prices
                        exec_isna = open_isna[i] if next_open else px_isna[prev]
                        held_now = np.abs(w) > 1e-12
                        frozen_mask = exec_isna & held_now
                        sig_pos = prev - self.signal_lag
                        # With `hold_fixed`: also the assets whose exchange is closed (without a signal, so that risk and benchmark stay
                        # whole) and held ones without a signal. The optimizer is told which positions cannot be traded, so that it does
                        # not fill their places a second time
                        if plans_ahead:
                            closed = exec_isna | px_isna[prev]
                            allowed = np.ones(n_assets, dtype=bool)
                            if tradable_m is not None:
                                allowed &= np.where(closed, member_m[prev], tradable_m[prev])
                            if write_off is not None:
                                allowed &= ~write_off
                            frozen_mask |= held_now & closed & allowed
                            recent = stale_streak[prev] <= max(self.holiday_hold_bars, 5)
                            scored = sig_notna[sig_pos] if sig_pos >= 0 else np.zeros(n_assets, dtype=bool)
                            shown = (allowed & recent & (scored | held_now | (closed & listed_m[prev]))) | frozen_mask
                            decides = (shown & scored & ~closed).any() or (held_now & ~frozen_mask).any()
                            active_pos = np.flatnonzero(shown) if decides else np.empty(0, dtype=np.intp)
                        elif sig_pos >= 0:
                            tradable_mask = ~exec_isna & px_notna[prev] & sig_notna[sig_pos]
                            if ret_any_notna[prev]:
                                tradable_mask &= ret_notna[prev]
                            if tradable_m is not None:
                                tradable_mask &= tradable_m[prev]
                            # Single-exchange holiday guard: when a held position is open at execution (e.g. next_open
                            # after an exchange holiday, or signal_lag >= 1 when sig_pos fell on a 1-3 bar holiday),
                            # hold it unchanged rather than liquidating on a missing observation bar.
                            holiday_cap = (
                                self.holiday_hold_bars
                                if self.max_stale_bars is None
                                else min(self.holiday_hold_bars, self.max_stale_bars)
                            )
                            if holiday_cap > 0 and held_now.any():
                                holiday_gap = (stale_streak[prev] > 0) & (stale_streak[prev] <= holiday_cap)
                                if self.signal_lag > 0:
                                    holiday_gap |= (stale_streak[sig_pos] > 0) & (stale_streak[sig_pos] <= holiday_cap)
                                holiday_hold = held_now & (~tradable_mask) & holiday_gap
                                if tradable_false_m is not None:
                                    holiday_hold &= ~tradable_false_m[prev]
                                if write_off is not None:
                                    holiday_hold &= ~write_off
                                frozen_mask |= holiday_hold
                            active_pos = np.flatnonzero(tradable_mask)
                        else:
                            active_pos = np.empty(0, dtype=np.intp)
                        any_frozen = bool(frozen_mask.any())

                        if len(active_pos) == 0:
                            target = np.zeros(n_assets, dtype=float)
                            if any_frozen:
                                target[frozen_mask] = w[frozen_mask]
                        else:
                            tradable_cols = assets[active_pos]
                            lookback_returns = self.returns.loc[date_list[i - min_start_index] : date_prev]
                            active_lookback = lookback_returns[tradable_cols]
                            if plans_ahead:
                                active_signals = pd.Series(np.nan, index=tradable_cols, dtype=float)
                                if sig_pos >= 0:
                                    active_signals = self.signals.loc[date_list[sig_pos]].reindex(tradable_cols).astype(float).mask(closed[active_pos])
                            else:
                                active_signals = self.signals.loc[date_list[sig_pos]].reindex(tradable_cols)
                            curr_active = w[active_pos]
                            if np.isnan(curr_active).any():
                                curr_active = np.where(np.isnan(curr_active), 0.0, curr_active)
                            active_curr_w = pd.Series(curr_active, index=tradable_cols, dtype=float)
                            with warnings.catch_warnings(record=True) as caught:
                                warnings.simplefilter("always")
                                self.config.optimizer.fit(active_lookback)
                                if plans_ahead:
                                    self.config.optimizer.hold_fixed(pd.Series(w[frozen_mask], index=assets[frozen_mask], dtype=float))
                                raw_tw = self.config.optimizer.transform(active_signals, active_curr_w)
                            if caught:
                                opt_warnings[date_list[i]] = " | ".join(str(cw.message) for cw in caught)
                                for cw in caught:
                                    warnings.warn(cw.message, cw.category, stacklevel=2)
                            if isinstance(raw_tw, pd.Series) and raw_tw.index.equals(tradable_cols):
                                target = np.zeros(n_assets, dtype=float)
                                target[active_pos] = raw_tw.to_numpy(dtype=float, na_value=np.nan)
                            else:
                                target = raw_tw.reindex(assets).to_numpy(dtype=float, na_value=np.nan)
                            target = np.where(np.isfinite(target), target, 0.0)
                            if any_frozen:
                                frozen_weights = w[frozen_mask]
                                frozen_gross = skipna_sum(np.abs(frozen_weights))
                                active_gross = skipna_sum(np.abs(target[~frozen_mask]))
                                if bool(getattr(self.config.optimizer, "dollar_neutral", False)) and active_gross > 1e-12:
                                    raw_budget = float(getattr(self.config.optimizer, "budget", 1.0)) * float(
                                        getattr(self.config.optimizer, "leverage", 1.0)
                                    )
                                    opt_budget = raw_budget if (np.isfinite(raw_budget) and raw_budget > 0.0) else 1.0
                                    if getattr(self.config.optimizer, "vol_target", None) is not None:
                                        max_lev = getattr(self.config.optimizer, "max_leverage", None)
                                        gross_cap = (
                                            float(max_lev)
                                            if (max_lev is not None and np.isfinite(float(max_lev)) and float(max_lev) > 0.0)
                                            else max(opt_budget, active_gross)
                                        )
                                    else:
                                        gross_cap = max(active_gross, opt_budget) if active_gross <= opt_budget + 1e-12 else active_gross

                                    pos_mask = (~frozen_mask) & (target > 0.0)
                                    neg_mask = (~frozen_mask) & (target < 0.0)
                                    frozen_pos = skipna_sum(np.where(frozen_weights > 0.0, frozen_weights, 0.0))
                                    frozen_neg = skipna_sum(np.where(frozen_weights < 0.0, -frozen_weights, 0.0))
                                    pos_sum = skipna_sum(target[pos_mask])
                                    neg_sum = skipna_sum(-target[neg_mask])
                                    # Match total long and short sides while keeping active leg multipliers in [0, 1]
                                    # so neither budget nor per-asset box bounds can be exceeded.
                                    side_cap = 0.5 * min(gross_cap, active_gross + frozen_gross)
                                    matched_side = min(side_cap, frozen_pos + pos_sum, frozen_neg + neg_sum)
                                    if matched_side >= max(frozen_pos, frozen_neg) - 1e-12:
                                        if pos_sum > 1e-12:
                                            target[pos_mask] *= min(1.0, max(0.0, matched_side - frozen_pos) / pos_sum)
                                        if neg_sum > 1e-12:
                                            target[neg_mask] *= min(1.0, max(0.0, matched_side - frozen_neg) / neg_sum)
                                    else:
                                        rem_gross = max(0.0, gross_cap - frozen_gross)
                                        if frozen_pos >= frozen_neg:
                                            target[pos_mask] = 0.0
                                            if neg_sum > 1e-12:
                                                target[neg_mask] *= min(1.0, rem_gross / neg_sum)
                                        else:
                                            target[neg_mask] = 0.0
                                            if pos_sum > 1e-12:
                                                target[pos_mask] *= min(1.0, rem_gross / pos_sum)
                                elif not plans_ahead:
                                    avail_scale = max(0.0, 1.0 - frozen_gross)
                                    target = target * avail_scale
                                target[frozen_mask] = frozen_weights

                        if has_trade_limits:
                            target, unfilled = self._apply_trade_limits(
                                target, w, adv_m[prev] if adv_m is not None else None, mv
                            )

                        raw_exec_cost = 0.0
                        if exec_models:
                            curr_s = pd.Series(w, index=assets, dtype=float)
                            target_s = pd.Series(target, index=assets, dtype=float)
                            exec_prices = (
                                self.opens.loc[date_list[i]].reindex(assets) if next_open else self.prices.loc[date_prev]
                            )
                            raw_exec_cost = sum(
                                float(
                                    m.compute_cost(
                                        current_weights=curr_s,
                                        target_weights=target_s,
                                        prices=exec_prices,
                                        portfolio_value=mv,
                                    )
                                )
                                for m in exec_models
                            )
                        if not np.isfinite(float(raw_exec_cost)):
                            raise FloatingPointError(f"Non-finite execution cost ({raw_exec_cost}).")
                        execution_cost = min(max(float(raw_exec_cost), 0.0), mv)
                        daily_to = skipna_sum(np.abs(target - w))
                except Exception as exc:
                    if self.strict:
                        raise
                    failures[date_list[i]] = f"{type(exc).__name__}: {exc}"
                    if self.verbose:
                        print(f"\nWarning on date {date_list[i]} during rebalance: {exc}. Carrying held weights forward.")
                    target = w
                    execution_cost = 0.0
                    daily_to = 0.0
                    unfilled = 0.0

                # Step 2: Deduct pure execution costs and accrue market + per-bar funding P&L
                mv_after_cost = max(mv - execution_cost, 0.0)
                w = target
                target_weights_m[i] = target

                price_ret = skipna_sum(w * post_rets)
                col_fund_ret = skipna_sum(-w * (fund_m[i] if fund_m is not None else zero_row))
                model_fund_cost = 0.0
                if fund_models and not self._has_pipeline_funding and mv_after_cost > 1e-12:
                    held_s = pd.Series(w, index=assets, dtype=float)
                    prev_prices = self.prices.loc[date_list[prev]]
                    for fm in fund_models:
                        if hasattr(fm, "update_market_state"):
                            fm.update_market_state(date=date_list[i])
                        c_fm = float(fm.compute_cost(held_s, held_s, prev_prices, mv_after_cost))
                        if np.isfinite(c_fm):
                            model_fund_cost += c_fm
                model_fund_ret = (-model_fund_cost / mv_after_cost) if mv_after_cost > 1e-12 else 0.0

                fund_ret = col_fund_ret + model_fund_ret
                post_gross = price_ret + fund_ret
                gross_ret = (1.0 + pre_gross) * (1.0 + post_gross) - 1.0
                trading_pnl = mv_after_cost * post_gross
                fund_dollar = mv_after_cost * fund_ret

                mv = max(mv_after_cost + trading_pnl, 0.0)
                net_pnl = mv - prev_mv
                net_ret = (mv / prev_mv - 1.0) if prev_mv > 1e-12 else 0.0

                denom = 1.0 + post_gross
                if denom > 1e-12 and mv > 1e-12:
                    w = (w * (1.0 + post_rets)) / denom
                else:
                    w = np.zeros(n_assets, dtype=float)
                if write_off is not None:
                    # Residual value of written-off positions is realised as cash
                    w = np.where(write_off, 0.0, w)

                portfolio_return[i] = net_ret
                gross_return[i] = gross_ret
                pnl[i] = net_pnl
                funding_pnl[i] = fund_dollar
                account_value[i] = mv
                weights_m[i] = w
                costs[i] = execution_cost
                turnover[i] = daily_to
                unfilled_turnover[i] = unfilled
        finally:
            # Publish state as pandas objects (also after a strict-mode error, so the partial run can be inspected)
            self.market_value = mv
            self.current_weights = pd.Series(w, index=assets, dtype=float)
            self.portfolio_return = pd.Series(portfolio_return, index=dates, dtype=float)
            self.gross_return = pd.Series(gross_return, index=dates, dtype=float)
            self.pnl = pd.Series(pnl, index=dates, dtype=float)
            self.funding_pnl = pd.Series(funding_pnl, index=dates, dtype=float)
            self.account_value = pd.Series(account_value, index=dates, dtype=float)
            # Column-major copies give the frames the same memory layout as frames filled row by row with
            # `.loc`, so reductions such as `weights.sum(axis=1)` add in the same order as before.
            self.weights = pd.DataFrame(np.asfortranarray(weights_m), index=dates, columns=assets, copy=False)
            self.target_weights_df = pd.DataFrame(
                np.asfortranarray(target_weights_m), index=dates, columns=assets, copy=False
            )
            self.costs = pd.Series(costs, index=dates, dtype=float)
            self.turnover = pd.Series(turnover, index=dates, dtype=float)
            self.frozen_weight = pd.Series(frozen_weight, index=dates, dtype=float)
            self.unfilled_turnover = pd.Series(unfilled_turnover, index=dates, dtype=float)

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
