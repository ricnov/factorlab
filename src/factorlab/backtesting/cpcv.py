"""
Strategy-level Combinatorial Purged Cross-Validation (CPCV) for FactorLab:
    src/factorlab/backtesting/cpcv.py

`BacktestEngine.run_backtest()` gives one historical path and therefore one Sharpe ratio. For a
strategy whose pipeline learns from data (an ML forecast, a PCA, a fixed-window IC combiner) that one
number depends on which part of the sample the model happened to be trained on. CPCV (Lopez de Prado
2018, ch. 12) splits the dates into `N` groups, trains the fitted part of the pipeline on every
combination of `N - k` groups and predicts the other `k`. The out-of-sample signals are then stitched
into `phi = (k / N) * C(N, k)` complete signal histories, and each one is run through the full
simulation (optimizer, costs, execution rules). The result is a distribution of out-of-sample Sharpe
ratios instead of a point estimate.

What is cross-validated and what is not
---------------------------------------
- Fitted pipeline steps (see `BacktestEngine._has_stateful_pipeline_steps`) are refitted for every
  split, on training dates only.
- Leading pipeline steps that learn nothing (rolling features, cross-sectional ranks, the forward
  return target) are computed once on the full sample, so rolling windows never straddle a removed
  test period.
- The optimizer keeps fitting on trailing returns only, exactly as in `run_backtest()`.

Purging
-------
A training row is dropped when the information it carries overlaps a test group. At the strategy level
that is more than the label horizon: a signal observed on the last test date is traded `signal_lag`
bars later and the position is held until the next rebalance. The default purge is therefore

    purge_bars = max(label horizon, 1) + signal_lag + (bars between rebalances - 1)

on both sides of every test group, followed by the embargo.

Reading the result
------------------
The paths are not independent: they share the same price history and their training sets overlap. The
spread of the path Sharpe ratios shows how sensitive the strategy is to the choice of training data. It
is not a standard error of the Sharpe ratio. CPCV models are also trained on data that comes after the
test period, so a path is not a historical simulation: use CPCV to compare and tune strategies and a
walk-forward run (`refit_every`) to report what would have been achievable in real time.

References
----------
- Lopez de Prado, M. (2018). Advances in Financial Machine Learning, ch. 7 and 12. Wiley.
- Arian, H., Norouzi, D., & Seco, L. (2024). Backtest Overfitting in the Machine Learning Era: A
  Comparison of Out-of-Sample Testing Methods in a Synthetic Controlled Environment. SSRN 4778909.
"""

import copy
import warnings
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from factorlab.core.base_transform import BaseTransform
from factorlab.core.pipeline import Pipeline

_PATH_KEYS = ("returns", "gross_returns", "turnover", "t-costs")


class PrecomputedPipeline(BaseTransform):
    """Stands in for a strategy's data pipeline and returns an already computed pipeline output."""

    is_stateful = False

    def __init__(self, frame: pd.DataFrame):
        super().__init__(name="PrecomputedPipeline", description="Returns a stored pipeline output.")
        self._frame = frame

    def fit(self, X, y=None) -> "PrecomputedPipeline":
        self._is_fitted = True
        return self

    def transform(self, X) -> pd.DataFrame:
        return self._frame


# ---------------------------------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------------------------------
@dataclass(repr=False)
class CPCVResult:
    """
    Output of `BacktestEngine.run_cpcv()`.

    Attributes
    ----------
    paths : pd.DataFrame
        Net per-period returns, one column per out-of-sample path (index: trading dates).
    gross_paths, turnover, costs : pd.DataFrame
        Pre-cost returns, turnover and execution costs (currency) of every path.
    path_stats : pd.DataFrame
        One row per path: n_obs, sharpe and gross_sharpe (annualized), ann_return, ann_vol,
        max_drawdown, ann_turnover, total_costs, psr (probability that the true Sharpe ratio is > 0).
    splits : pd.DataFrame
        One row per train/test split: test_groups, n_train, n_test and n_excluded (purged or embargoed)
        dates. `split_dates(i)` returns the dates themselves.
    groups : pd.Series
        Group id of every date.
    assignments : dict
        `{path_id: [(split_id, group_id), ...]}`: which split supplied the signals of each group.
    config : dict
        n_splits, n_test_splits, n_fits, n_paths, purge_bars, embargo_bars, embargo_pct, label_horizon,
        signal_lag, rebalance_gap and fitted (False when the pipeline has nothing to cross-validate).
    representative_path : int
        The path with the median Sharpe ratio (the lower of the two middle paths for an even count).
    trial_ids : list of str
        Ids of the trials logged to the engine's `TrialRegistry`, if any.
    path_results : dict
        Full `run_backtest()` output of every path plus its stitched out-of-sample `signals` (dates x
        assets) when `keep_results=True`, else empty.
    """

    paths: pd.DataFrame
    gross_paths: pd.DataFrame
    turnover: pd.DataFrame
    costs: pd.DataFrame
    path_stats: pd.DataFrame
    splits: pd.DataFrame
    groups: pd.Series
    assignments: Dict[int, List[Tuple[int, int]]]
    config: Dict[str, Any]
    representative_path: int
    name: str = ""
    ann_factor: int = 252
    fingerprint: Dict[str, Any] = field(default_factory=dict)
    trial_ids: List[str] = field(default_factory=list)
    path_results: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    _dates: Optional[pd.Index] = None
    _split_pos: List[Tuple[np.ndarray, np.ndarray]] = field(default_factory=list)

    @property
    def n_paths(self) -> int:
        return int(self.paths.shape[1])

    @property
    def sharpe(self) -> pd.Series:
        """Annualized Sharpe ratio of every path."""
        return self.path_stats["sharpe"]

    def split_dates(self, split_id: int) -> Tuple[pd.Index, pd.Index]:
        """Training and test dates of one split (dates in neither were purged or embargoed)."""
        if self._dates is None or not self._split_pos:
            raise ValueError("This result has no train/test splits (the pipeline had no fitted steps).")
        train_pos, test_pos = self._split_pos[int(split_id)]
        return self._dates[train_pos], self._dates[test_pos]

    def summary(self) -> pd.Series:
        """
        Distribution of the path Sharpe ratios: mean, median, standard deviation, min, 5% and 95%
        quantiles, max and the share of paths with a Sharpe ratio <= 0, plus the average annualized
        return and the average and worst maximum drawdown.
        """
        sr = self.path_stats["sharpe"].astype(float)
        ok = sr.dropna()
        out = {
            "n_paths": float(self.n_paths),
            "n_fits": float(self.config.get("n_fits", 0)),
            "sharpe_mean": float(ok.mean()) if len(ok) else np.nan,
            "sharpe_median": float(ok.median()) if len(ok) else np.nan,
            "sharpe_std": float(ok.std(ddof=1)) if len(ok) > 1 else np.nan,
            "sharpe_min": float(ok.min()) if len(ok) else np.nan,
            "sharpe_q05": float(ok.quantile(0.05)) if len(ok) else np.nan,
            "sharpe_q95": float(ok.quantile(0.95)) if len(ok) else np.nan,
            "sharpe_max": float(ok.max()) if len(ok) else np.nan,
            "share_sharpe_le_0": float((ok <= 0.0).mean()) if len(ok) else np.nan,
            "ann_return_mean": float(self.path_stats["ann_return"].mean()),
            "max_drawdown_mean": float(self.path_stats["max_drawdown"].mean()),
            "max_drawdown_worst": float(self.path_stats["max_drawdown"].min()),
        }
        return pd.Series(out, name=self.name or "cpcv")

    def __repr__(self) -> str:
        s = self.summary()
        return (
            f"<CPCVResult {self.name!r}: {self.n_paths} path(s) from {int(s['n_fits'])} fit(s), "
            f"Sharpe mean {s['sharpe_mean']:.2f}, std {s['sharpe_std']:.2f}, "
            f"min {s['sharpe_min']:.2f}, max {s['sharpe_max']:.2f}>"
        )


# ---------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------
def _level0(index: pd.Index) -> pd.Index:
    return index.get_level_values(0) if isinstance(index, pd.MultiIndex) else index


def label_horizon(pipe: Any) -> int:
    """
    Longest forward-looking label horizon (in bars) declared anywhere in a pipeline: the `horizon` of
    fitted steps that consume a `target_col`, and the `horizon` / `max_holding` of `Target` steps.
    Returns 0 when nothing is declared.
    """
    from factorlab.backtesting.engine import BacktestEngine
    from factorlab.targets.base import Target

    found = [int(h) for h in BacktestEngine._collect_target_horizons(pipe).values()]

    def _visit(node: Any) -> None:
        if node is None:
            return
        steps = getattr(node, "steps", None)
        if isinstance(steps, list):
            for _, step in steps:
                _visit(step)
            return
        for inner in ("_transformer", "base_transform"):
            sub = getattr(node, inner, None)
            if sub is not None and sub is not node:
                _visit(sub)
        if isinstance(node, Target):
            for attr in ("horizon", "max_holding"):
                val = getattr(node, attr, None)
                if isinstance(val, (int, np.integer)) and not isinstance(val, bool) and int(val) > 0:
                    found.append(int(val))

    _visit(pipe)
    return max(found, default=0)


def max_rebalance_gap(config: Any, dates: pd.Index) -> int:
    """Longest number of bars a position is held between two scheduled rebalances."""
    from factorlab.execution.rebalancer import Rebalancer

    reb = Rebalancer(config)
    start = min(max(int(getattr(config.optimizer, "window_size", 1)), 0), len(dates) - 1)
    pos = [i for i in range(start, len(dates)) if reb.is_rebalance_day(dates[i], dates)]
    if len(pos) < 2:
        return int(len(dates) - start)
    return int(np.diff(pos).max())


def _split_stateless_prefix(pipe: Any) -> Tuple[Optional[Pipeline], Any]:
    """Splits a `Pipeline` into its leading steps that learn nothing and the rest (from the first fitted step on)."""
    from factorlab.backtesting.engine import BacktestEngine

    if not isinstance(pipe, Pipeline):
        return None, pipe
    first = next((i for i, (_, t) in enumerate(pipe.steps) if BacktestEngine._has_stateful_pipeline_steps(t)), None)
    if first is None or first == 0:
        return None, pipe
    return Pipeline(pipe.steps[:first]), Pipeline(pipe.steps[first:])


def _warn_windowed_steps_between_fits(suffix: Any) -> None:
    """Windowed steps that sit between two fitted steps see the gapped training sample while fitting."""
    from factorlab.backtesting.engine import BacktestEngine

    steps = getattr(suffix, "steps", None)
    if not isinstance(steps, list):
        return
    stateful = [BacktestEngine._has_stateful_pipeline_steps(t) for _, t in steps]
    last_fit = max((i for i, s in enumerate(stateful) if s), default=-1)
    between = [
        name
        for i, (name, t) in enumerate(steps)
        if i < last_fit
        and not stateful[i]
        and (t.__class__.__name__ in {"RollingTransform", "ExpandingTransform"} or getattr(t, "window_size", None))
    ]
    if between:
        warnings.warn(
            f"run_cpcv: windowed step(s) {between} sit between fitted pipeline steps. While a split is fitted they "
            "are computed on the training dates only, so their windows span the removed test periods. Put steps "
            "that learn nothing before the first fitted step to avoid this.",
            RuntimeWarning,
            stacklevel=4,
        )


def _clone(obj: Any) -> Any:
    if obj is None:
        return None
    try:
        return copy.deepcopy(obj)
    except Exception as first_exc:
        try:
            from sklearn.base import clone as sk_clone

            return sk_clone(obj)
        except Exception:
            raise TypeError(
                f"run_cpcv cannot clone stateful object of type {type(obj).__name__}: {first_exc}"
            ) from first_exc


def _fit_split_blocks(suffix: Any, base: pd.DataFrame, dates: pd.Index, tasks: List[tuple]) -> Dict[Tuple[int, int], pd.DataFrame]:
    """
    Fits the pipeline on the training dates of each split and returns its output on every test group:
    `{(split_id, group_id): rows of the pipeline output on that group's dates}`.
    """
    base_l0 = _level0(base.index)
    out: Dict[Tuple[int, int], pd.DataFrame] = {}
    for split_id, train_pos, test_groups in tasks:
        model = _clone(suffix)
        try:
            model.fit(base.loc[base_l0.isin(dates[train_pos])])
            res = model.transform(base)
        except Exception as exc:
            raise RuntimeError(
                f"run_cpcv: the pipeline failed on split {split_id} (test groups {[g for g, _ in test_groups]}, "
                f"{len(train_pos)} training dates): {type(exc).__name__}: {exc}"
            ) from exc
        res_l0 = _level0(res.index)
        for gid, pos in test_groups:
            out[(split_id, gid)] = res.loc[res_l0.isin(dates[pos])]
    return out


def _child_engine(engine: Any, frame: pd.DataFrame) -> Any:
    """A copy of the engine that simulates a precomputed pipeline output and logs nothing."""
    child = copy.copy(engine)
    cfg = copy.copy(engine.config)
    cfg.data_pipeline = PrecomputedPipeline(frame)
    cfg.optimizer = _clone(cfg.optimizer)
    cfg.cost_model = _clone(getattr(cfg, "cost_model", None))
    child.config = cfg
    child.data = frame
    child.results = {}
    child.registry = None
    child.trial_params = None
    child.trial_id_ = None
    child.refit_every = None
    child.verbose = False
    return child


def _simulate_paths(engine: Any, frames: Dict[int, pd.DataFrame], keep_results: bool) -> Dict[int, Dict[str, Any]]:
    out: Dict[int, Dict[str, Any]] = {}
    for pid, frame in frames.items():
        child = _child_engine(engine, frame)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = child.run_backtest()
        kept = {**res, "signals": child.signals} if keep_results else {k: res[k] for k in _PATH_KEYS}
        out[pid] = {"results": kept, "warnings": [(w.category, str(w.message)) for w in caught]}
    return out


def _chunks(items: list, n: int) -> List[list]:
    return [items[i::n] for i in range(n) if items[i::n]]


def _max_drawdown(r: pd.Series) -> float:
    wealth = (1.0 + r.fillna(0.0)).cumprod()
    peak = wealth.cummax().clip(lower=1.0)
    return float((wealth / peak - 1.0).min()) if len(wealth) else np.nan


def _ann_sharpe(r: pd.Series, ann_factor: int) -> float:
    x = r.dropna()
    sd = float(x.std(ddof=1)) if len(x) > 1 else 0.0
    return float(x.mean() / sd * np.sqrt(ann_factor)) if sd > 1e-12 else np.nan


def path_statistics(
    paths: pd.DataFrame, gross: pd.DataFrame, turnover: pd.DataFrame, costs: pd.DataFrame, ann_factor: int
) -> pd.DataFrame:
    """Per-path performance table used by `CPCVResult.path_stats`."""
    from factorlab.research.overfitting import _psr

    rows = {}
    for pid in paths.columns:
        r = paths[pid].dropna().astype(float)
        n = len(r)
        growth = float((1.0 + r).prod()) if n else np.nan
        rows[pid] = {
            "n_obs": int(n),
            "sharpe": _ann_sharpe(r, ann_factor),
            "gross_sharpe": _ann_sharpe(gross[pid], ann_factor),
            "ann_return": float(max(growth, 0.0) ** (ann_factor / n) - 1.0) if n else np.nan,
            "ann_vol": float(r.std(ddof=1) * np.sqrt(ann_factor)) if n > 1 else np.nan,
            "max_drawdown": _max_drawdown(r),
            "ann_turnover": float(turnover[pid].sum() / n * ann_factor) if n else np.nan,
            "total_costs": float(costs[pid].sum()),
            "psr": _psr(r, 0.0),
        }
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "path"
    return out


def _median_path(sharpe: pd.Series) -> int:
    """Path with the median Sharpe ratio; the lower of the two middle paths when their number is even."""
    ok = sharpe.dropna().sort_values(kind="stable")
    if ok.empty:
        return int(sharpe.index[0])
    return int(ok.index[(len(ok) - 1) // 2])


def _fingerprint(engine: Any, cv_config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    from factorlab.research.overfitting import describe_backtest

    desc = describe_backtest(engine)
    if cv_config is None:
        return {"backtest": desc}
    # Walk-forward refit options play no role in CPCV
    desc["engine"] = {k: v for k, v in desc.get("engine", {}).items() if k not in {"refit_every", "fit_window"}}
    return {"backtest": desc, "cpcv": dict(cv_config)}


def _assemble(engine: Any, sims: Dict[int, Dict[str, Any]], keep_results: bool, **kwargs: Any) -> CPCVResult:
    pids = sorted(sims)
    frames = {key: pd.DataFrame({p: sims[p]["results"][key] for p in pids}) for key in _PATH_KEYS}
    for fr in frames.values():
        fr.columns.name = "path"
    stats = path_statistics(frames["returns"], frames["gross_returns"], frames["turnover"], frames["t-costs"], engine.ann_factor)
    return CPCVResult(
        paths=frames["returns"],
        gross_paths=frames["gross_returns"],
        turnover=frames["turnover"],
        costs=frames["t-costs"],
        path_stats=stats,
        representative_path=_median_path(stats["sharpe"]),
        name=str(getattr(engine.config, "name", "") or ""),
        ann_factor=int(engine.ann_factor),
        path_results={p: sims[p]["results"] for p in pids} if keep_results else {},
        **kwargs,
    )


def _reemit(sims: Dict[int, Dict[str, Any]]) -> None:
    """Re-raises the warnings of the path simulations once each, with the number of paths affected."""
    seen: Dict[Tuple[Any, str], int] = {}
    for sim in sims.values():
        for key in set(sim["warnings"]):
            seen[key] = seen.get(key, 0) + 1
    for (category, message), count in seen.items():
        warnings.warn(f"run_cpcv ({count} of {len(sims)} paths): {message}", category, stacklevel=4)


# ---------------------------------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------------------------------
def run_strategy_cpcv(
    engine: Any,
    n_splits: int = 6,
    n_test_splits: int = 2,
    embargo_pct: float = 0.01,
    purge_bars: Optional[int] = None,
    log: Optional[str] = "median",
    n_jobs: int = 1,
    keep_results: bool = False,
) -> CPCVResult:
    """Implementation of `BacktestEngine.run_cpcv()`; see that method for the parameters."""
    from factorlab.backtesting.engine import BacktestEngine
    from factorlab.learning.cross_validation import CombinatorialPurgedCV

    if log not in {None, "none", "median", "all"}:
        raise ValueError("log must be 'median', 'all' or None.")
    if purge_bars is not None and int(purge_bars) < 0:
        raise ValueError("purge_bars must be >= 0 when specified.")
    if int(n_jobs) == 0:
        raise ValueError("n_jobs must not be 0.")
    CombinatorialPurgedCV(n_splits=n_splits, n_test_splits=n_test_splits, embargo_pct=embargo_pct)  # validates
    log_mode = None if log in {None, "none"} else log

    pipe = engine.config.data_pipeline
    fitted = hasattr(pipe, "fit") and hasattr(pipe, "transform") and BacktestEngine._has_stateful_pipeline_steps(pipe)
    if not fitted:
        warnings.warn(
            "run_cpcv: the data pipeline has no fitted steps, so there is nothing to cross-validate and every path "
            "would be the same backtest. Returning the single run_backtest() path.",
            RuntimeWarning,
            stacklevel=3,
        )
        registry = engine.registry
        if log_mode is None:
            engine.registry = None
        try:
            res = engine.run_backtest()  # logs itself when the engine has a registry
        finally:
            engine.registry = registry
        kept = {**res, "signals": engine.signals} if keep_results else {k: res[k] for k in _PATH_KEYS}
        sims = {0: {"results": kept, "warnings": []}}
        dates = _level0(engine.data.index).unique().sort_values()
        out = _assemble(
            engine,
            sims,
            keep_results,
            splits=pd.DataFrame(columns=["test_groups", "n_train", "n_test", "n_excluded"]),
            groups=pd.Series(0, index=dates, name="group"),
            assignments={0: []},
            config={"n_splits": 1, "n_test_splits": 1, "n_fits": 0, "n_paths": 1, "purge_bars": 0, "embargo_bars": 0,
                    "embargo_pct": 0.0, "label_horizon": 0, "signal_lag": int(engine.signal_lag), "rebalance_gap": 1,
                    "fitted": False},
            fingerprint=_fingerprint(engine, None),
        )
        if log_mode is not None and engine.registry is not None and engine.trial_id_ is not None:
            out.trial_ids = [engine.trial_id_]
        return out

    data = engine.data
    dates = _level0(data.index).unique().sort_values()
    n_dates = len(dates)
    opt_win = int(getattr(engine.config.optimizer, "window_size", 1))
    if n_dates <= opt_win:
        raise ValueError(f"Insufficient history ({n_dates} dates) for optimizer window_size={opt_win}.")

    h_label = label_horizon(pipe)
    gap = max_rebalance_gap(engine.config, dates)
    purge = int(purge_bars) if purge_bars is not None else max(h_label, 1) + int(engine.signal_lag) + max(gap - 1, 0)
    cv = CombinatorialPurgedCV(n_splits=n_splits, n_test_splits=n_test_splits, embargo_pct=embargo_pct, horizon=purge)
    embargo_bars = int(np.ceil(n_dates * cv.embargo_pct))

    # The splitter works on date positions; a surrogate daily calendar keeps it independent of the index type
    surrogate = pd.DataFrame(index=pd.date_range("2000-01-01", periods=n_dates, freq="D"))
    split_pos = [(np.asarray(tr), np.asarray(te)) for tr, te in cv.split(surrogate)]
    folds = np.array_split(np.arange(n_dates), cv.n_splits)
    combos = list(combinations(range(cv.n_splits), cv.n_test_splits))
    assignments = {int(p): [(int(s), int(g)) for s, g in pairs] for p, pairs in cv.get_path_assignments().items()}

    group_len = min(len(f) for f in folds)
    n_train = np.array([len(tr) for tr, _ in split_pos])
    if n_train.min() < 2:
        worst = int(n_train.argmin())
        raise ValueError(
            f"run_cpcv: split {worst} (test groups {combos[worst]}) has {int(n_train.min())} training dates left after "
            f"purging {purge} bars on each side of every test group and a {embargo_bars}-bar embargo (groups have "
            f"about {group_len} bars). Use fewer groups, or pass a smaller purge_bars or embargo_pct."
        )
    nominal = n_dates * (cv.n_splits - cv.n_test_splits) / cv.n_splits
    if n_train.min() < 0.5 * nominal:
        warnings.warn(
            f"run_cpcv: purging ({purge} bars) and the embargo ({embargo_bars} bars) remove more than half of the "
            f"training data in some splits ({int(n_train.min())} of about {int(nominal)} dates remain). Consider "
            "fewer groups.",
            RuntimeWarning,
            stacklevel=3,
        )

    prefix, suffix = _split_stateless_prefix(pipe)
    _warn_windowed_steps_between_fits(suffix)
    base = prefix.fit_transform(data) if prefix is not None else data

    if engine.verbose:
        print(
            f"--- CPCV: {len(combos)} fits on {cv.n_splits} groups of about {group_len} bars, {len(assignments)} paths, "
            f"purge {purge} bars, embargo {embargo_bars} bars ---"
        )

    tasks = [(s, split_pos[s][0], [(g, folds[g]) for g in combos[s]]) for s in range(len(combos))]
    workers = 1
    if int(n_jobs) != 1:
        from joblib import Parallel, delayed, effective_n_jobs

        workers = max(1, int(effective_n_jobs(int(n_jobs))))
    if workers == 1:
        blocks = _fit_split_blocks(suffix, base, dates, tasks)
    else:
        blocks = {}
        for part in Parallel(n_jobs=workers)(
            delayed(_fit_split_blocks)(suffix, base, dates, chunk) for chunk in _chunks(tasks, workers)
        ):
            blocks.update(part)

    frames: Dict[int, pd.DataFrame] = {}
    for pid, pairs in assignments.items():
        stitched = pd.concat([blocks[pair] for pair in pairs], axis=0)
        frames[pid] = stitched.loc[~stitched.index.duplicated(keep="last")].reindex(data.index)
    del blocks

    if workers == 1:
        sims = _simulate_paths(engine, frames, keep_results)
    else:
        sims = {}
        for part in Parallel(n_jobs=workers)(
            delayed(_simulate_paths)(engine, dict(chunk), keep_results) for chunk in _chunks(list(frames.items()), workers)
        ):
            sims.update(part)
    del frames
    _reemit(sims)

    cv_config = {"n_splits": cv.n_splits, "n_test_splits": cv.n_test_splits, "purge_bars": purge, "embargo_pct": cv.embargo_pct}
    groups = pd.Series(0, index=dates, name="group")
    for gid, pos in enumerate(folds):
        groups.iloc[pos] = gid
    splits = pd.DataFrame(
        {
            "test_groups": [tuple(c) for c in combos],
            "n_train": [len(tr) for tr, _ in split_pos],
            "n_test": [len(te) for _, te in split_pos],
            "n_excluded": [n_dates - len(tr) - len(te) for tr, te in split_pos],
        }
    )
    splits.index.name = "split"
    out = _assemble(
        engine,
        sims,
        keep_results,
        splits=splits,
        groups=groups,
        assignments=assignments,
        config={**cv_config, "n_fits": len(combos), "n_paths": len(assignments), "embargo_bars": embargo_bars,
                "label_horizon": h_label, "signal_lag": int(engine.signal_lag), "rebalance_gap": gap, "fitted": True},
        fingerprint=_fingerprint(engine, cv_config),
        _dates=dates,
        _split_pos=split_pos,
    )
    if engine.registry is not None and log_mode is not None:
        ids = engine.registry.log_cpcv(out, params=engine.trial_params, which=log_mode)
        out.trial_ids = [ids] if isinstance(ids, str) else list(ids)
    if engine.verbose:
        print(f"--- CPCV complete: {out!r} ---\n")
    return out
