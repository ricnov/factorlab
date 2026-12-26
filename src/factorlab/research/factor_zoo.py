"""
Testing a set of factors honestly
    src/factorlab/research/factor_zoo.py

A factor "works" in a backtest far more often than it works afterwards. Three things make the difference,
and :func:`evaluate_factor_zoo` applies all three to every factor in the same way:

1. **Costs.** Each factor is traded as a long-short portfolio with the bar-by-bar accounting of
   :func:`~factorlab.factors.analysis.net_of_cost.net_factor_returns`: turnover against drifted weights, a cost
   per trade that can differ by stock and day, a fee for borrowing the short side, and one bar between seeing
   the factor and trading on it.
2. **The number of things tried.** The net return series of every factor is logged to a
   :class:`~factorlab.research.overfitting.TrialRegistry`. The Deflated Sharpe Ratio, the Romano-Wolf
   p-value and the Benjamini-Yekutieli q-value then judge each factor against the whole set, not alone.
3. **A direction fixed in advance.** The sign and the holding period of each factor come from the catalogue
   (or from the caller), never from the data being tested. A factor that earns its return with the opposite
   sign fails.

The table also says whether a factor adds anything to the textbook styles (the intercept of a regression of
its return on the returns of the control factors and the market), and how it did in each period, because a
figure pooled over calm and stressed markets can hide two opposite results.

References
----------
- Harvey, C., Liu, Y., & Zhu, H. (2016). ... and the Cross-Section of Expected Returns. RFS 29(1).
- Romano, J., & Wolf, M. (2005). Stepwise multiple testing as formalized data snooping. Econometrica 73(4).
- Bailey, D., & López de Prado, M. (2014). The Deflated Sharpe Ratio. Journal of Portfolio Management 40(5).
- Novy-Marx, R., & Velikov, M. (2016). A Taxonomy of Anomalies and Their Trading Costs. RFS 29(1).
- Chen, A., & Welch, I. (2026). What Useful Alphas? arXiv 2607.06502.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from factorlab.factors.analysis.ic import _newey_west_se_mean
from factorlab.factors.analysis.net_of_cost import factor_portfolio_weights, net_factor_returns, net_portfolio_returns
from factorlab.research.hedged_learning import _check_event_horizon, _dates_with_values, _fresh, _Snapshots, hedged_portfolio_weights
from factorlab.research.overfitting import TrialRegistry
from factorlab.research.signal_monitor import cross_sectional_ic

__all__ = ["FactorZooResult", "evaluate_factor_zoo", "forward_returns", "spanning_alpha", "VERDICTS"]

#: Verdicts of :func:`evaluate_factor_zoo`, strongest first.
VERDICTS: Tuple[str, ...] = (
    "holds",
    "holds, explained by the controls",
    "significant alone, not after correction",
    "positive, not significant",
    "fails",
)


def forward_returns(returns: pd.Series, horizon: int) -> pd.Series:
    """
    Simple return over the next ``horizon`` bars, on the index of ``returns`` (missing where not yet realised
    or where a bar inside the horizon is missing).
    """
    wide = returns.unstack(level=1).sort_index()
    log = np.log1p(wide.where(wide > -1.0))
    ahead = log.shift(-1).iloc[::-1].rolling(int(horizon), min_periods=int(horizon)).sum().iloc[::-1]
    out = np.expm1(ahead).stack(future_stack=True)
    return out.reindex(returns.index).rename(f"fwd_ret_{int(horizon)}")


def _nw_t(x: np.ndarray, lags: Optional[int] = None) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan
    lag = int(np.floor(4.0 * (len(x) / 100.0) ** (2.0 / 9.0))) if lags is None else int(lags)
    se = _newey_west_se_mean(x, max_lags=lag)
    return float(x.mean() / se) if np.isfinite(se) and se > 0.0 else np.nan


def spanning_alpha(y: pd.Series, controls: pd.DataFrame, ann_factor: int = 252,
                   lags: Optional[int] = None) -> Dict[str, float]:
    """
    Intercept of a regression of a return series on control return series, with a Newey-West t-statistic.

    Returns ``alpha_ann`` (annualized), ``alpha_t`` and ``r2``. An alpha near zero means the series is a
    repackaging of the controls.
    """
    frame = pd.concat([y.rename("__y"), controls], axis=1).dropna(how="any")
    n, k = len(frame), controls.shape[1]
    if n < k + 10:
        return {"alpha_ann": np.nan, "alpha_t": np.nan, "r2": np.nan}
    target = frame["__y"].to_numpy(dtype=float)
    design = np.column_stack([np.ones(n), frame.drop(columns="__y").to_numpy(dtype=float)])
    coef, *_ = np.linalg.lstsq(design, target, rcond=None)
    resid = target - design @ coef
    lag = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))) if lags is None else int(lags)
    lag = min(max(lag, 0), max(n - 2, 0))
    bread = np.linalg.pinv(design.T @ design)
    scores = design * resid[:, None]
    meat = scores.T @ scores
    for j in range(1, lag + 1):
        gamma = scores[j:].T @ scores[:-j]
        meat += (1.0 - j / (lag + 1.0)) * (gamma + gamma.T)
    dof_scale = float(n) / float(max(n - design.shape[1], 1))
    cov = (bread @ meat @ bread) * dof_scale
    se = float(np.sqrt(max(cov[0, 0], 0.0)))
    total = float(((target - target.mean()) ** 2).sum())
    return {
        "alpha_ann": float(coef[0] * ann_factor),
        "alpha_t": float(coef[0] / se) if se > 0.0 else np.nan,
        "r2": float(1.0 - (resid ** 2).sum() / total) if total > 0.0 else np.nan,
    }


@dataclass
class FactorZooResult:
    """
    Outcome of :func:`evaluate_factor_zoo`.

    Attributes
    ----------
    table : pd.DataFrame
        One row per factor, best net Sharpe ratio first. See :func:`evaluate_factor_zoo` for the columns.
    by_period : pd.DataFrame
        Net Sharpe ratio of each factor in each period (and ``all``).
    net_returns, gross_returns : pd.DataFrame
        Daily long-short returns of each factor over the test window; days on which a factor could not form
        a portfolio are zero.
    registry : TrialRegistry
        Holds every trial of this run (and whatever it held before).
    settings : dict
        What was tested and how: window, costs, hurdles, trial counts.
    """

    table: pd.DataFrame
    by_period: pd.DataFrame
    net_returns: pd.DataFrame
    gross_returns: pd.DataFrame
    registry: TrialRegistry
    settings: Dict[str, Any] = field(default_factory=dict)

    def verdicts(self) -> pd.Series:
        """Number of factors per verdict, strongest first."""
        counts = self.table["verdict"].value_counts()
        return counts.reindex([v for v in VERDICTS if v in counts.index])

    def holding(self) -> List[str]:
        """Names of the factors that hold after costs and the multiple-testing correction."""
        return list(self.table.index[self.table["verdict"].isin(VERDICTS[:2])])


def bhy_floor(n_trials: int, n_boot: int) -> float:
    """Smallest Benjamini-Yekutieli q-value a single factor can reach with ``n_boot`` bootstrap draws."""
    m = max(int(n_trials), 1)
    return float(min(1.0, m * np.sum(1.0 / np.arange(1, m + 1)) / (int(n_boot) + 1.0)))


def bootstrap_draws(n_trials: int, fdr: float = 0.10, margin: float = 4.0, minimum: int = 1000, maximum: int = 20000) -> int:
    """
    Bootstrap draws that let one factor among ``n_trials`` reach a q-value of ``fdr / margin``.

    Capped at ``maximum`` because the bootstrap keeps ``n_boot x n_dates`` indices in memory.
    """
    m = max(int(n_trials), 1)
    needed = int(np.ceil(float(margin) * m * np.sum(1.0 / np.arange(1, m + 1)) / float(fdr)))
    return int(min(max(needed, int(minimum) if margin > 1.0 else 20), int(maximum)))


def _catalogue_defaults(names: Sequence[str]) -> Tuple[Dict[str, int], Dict[str, int], Dict[str, bool], pd.DataFrame]:
    from factorlab.factors.library.equity.catalog import EQUITY_FACTORS

    signs = {n: EQUITY_FACTORS[n].sign for n in names if n in EQUITY_FACTORS}
    holds = {n: EQUITY_FACTORS[n].holding_bars for n in names if n in EQUITY_FACTORS}
    ties = {n: EQUITY_FACTORS[n].discrete for n in names if n in EQUITY_FACTORS}
    labels = pd.DataFrame({n: {"theme": EQUITY_FACTORS[n].theme, "origin": EQUITY_FACTORS[n].origin}
                           for n in names if n in EQUITY_FACTORS}).T
    return signs, holds, ties, labels


def evaluate_factor_zoo(
    factors: pd.DataFrame,
    returns: pd.Series,
    signs: Optional[Mapping[str, int]] = None,
    holding_bars: Optional[Union[int, Mapping[str, int]]] = None,
    discrete: Optional[Iterable[str]] = None,
    universe: Optional[pd.Series] = None,
    cost_bps: Union[float, pd.Series] = 10.0,
    borrow_bps: float = 30.0,
    quantiles: int = 5,
    lag: int = 1,
    start: Optional[Any] = None,
    end: Optional[Any] = None,
    periods: Optional[Mapping[str, Tuple[Any, Any]]] = None,
    controls: Optional[Sequence[str]] = None,
    market: Optional[pd.Series] = None,
    registry: Optional[TrialRegistry] = None,
    labels: Optional[pd.DataFrame] = None,
    fdr: float = 0.10,
    ann_factor: int = 252,
    n_boot: Optional[int] = None,
    delisting_return: Optional[float] = None,
    random_state: int = 42,
    trial_params: Optional[Mapping[str, Any]] = None,
    risk_model: Optional[Any] = None,
    hedge: Union[None, str, Sequence[str]] = ("market", "beta"),
    target_vol: float = 0.10,
    min_assets: int = 20,
    trade_rate: float = 1.0,
) -> FactorZooResult:
    """
    Trade every factor net of costs, log every trial, and judge each one against the whole set.

    Parameters
    ----------
    factors : pd.DataFrame
        Raw factor values on a ``(date, asset)`` index, one column per factor. The value at date ``t`` must
        use data up to ``t`` only.
    returns : pd.Series
        Simple one-bar returns on the same kind of index; the value at ``t`` is earned over ``(t-1, t]``.
    signs : mapping, optional
        ``+1`` when a high value should be followed by a high return, ``-1`` for the opposite. Default: the
        equity catalogue's sign for factors it knows, ``+1`` for the others. Decide it before looking.
    holding_bars : int or mapping, optional
        Bars a position is held (overlapping cohorts, so ``1 / holding_bars`` of the book is renewed each
        bar). Default: the catalogue's holding period, 21 for unknown factors.
    discrete : iterable of str, optional
        Factors with many ties (scores, indicators). They are traded with rank weights over the whole
        universe; the others as the top minus the bottom quantile, equally weighted.
    universe : pd.Series, optional
        Boolean, ``(date, asset)``: where a factor value counts. Values elsewhere are ignored.
    cost_bps : float or pd.Series
        One-way cost per trade in basis points; a ``(date, asset)`` Series gives a cost per stock and day.
    borrow_bps : float
        Yearly fee on the short side, in basis points of its value.
    quantiles, lag
        Number of quantiles, and bars between observing a factor and trading on it (default 1: a factor
        seen at today's close is traded at tomorrow's).
    start, end : date-like, optional
        Test window. Statistics, the registry and the corrections use these dates only.
    periods : mapping, optional
        ``{name: (first date, last date)}`` (``None`` for an open end) for the table by period.
    controls : sequence of str, optional
        Columns of ``factors`` that are textbook styles. Each factor's net return is regressed on their
        gross long-short returns (and ``market``); the intercept is what the factor adds. A control is
        regressed on the other controls.
    market : pd.Series, optional
        Market return by date, added to the controls.
    registry : TrialRegistry, optional
        Where the trials are logged. Pass the registry of your research project so that earlier trials count
        too; by default a new in-memory one is used.
    labels : pd.DataFrame, optional
        Extra columns for the table, indexed by factor (for example ``theme`` and ``origin``).
    fdr : float
        False discovery rate of the "holds" verdict.
    n_boot : int, optional
        Bootstrap draws behind the p-values. A bootstrap p-value cannot go below ``1 / (n_boot + 1)``, and the
        Benjamini-Yekutieli q-value of the best factor is that p-value times ``m (1 + 1/2 + ... + 1/m)`` for
        ``m`` trials: with 60 trials and 500 draws no factor could ever reach 10%, whatever its strength. The
        default is therefore sized from the number of trials (``bootstrap_draws``); a smaller value given by
        hand raises a warning when it makes the "holds" verdict unreachable.
    trial_params : mapping, optional
        Added to the parameters of every logged trial (for example the universe and the cost model).
    risk_model : FactorRiskModel, optional
        Trade every factor as a hedged portfolio at constant forecast risk
        (:func:`~factorlab.research.hedged_learning.hedged_portfolio_weights`) instead of the top minus the bottom
        quantile: ``quantiles`` and ``discrete`` then play no part. Market and beta moves are most of the noise of a
        quantile spread, so the same factor gets a sharper test, at about twice the turnover. Choose the portfolio
        before looking: testing every factor both ways doubles the number of trials.
    hedge, target_vol, min_assets
        With ``risk_model``: risk factors to hedge, yearly forecast volatility of the portfolios, and the stocks a day
        needs for a portfolio. The factors enter as centred ranks. Here the holding period counts bars of ``returns``;
        without ``risk_model`` it counts the dates of the factor, so a factor that is not given on every bar is held
        for different lengths of time by the two kinds of portfolio.
    trade_rate : float
        Share of the gap to the target portfolio traded on every bar
        (:func:`~factorlab.factors.analysis.net_of_cost.net_portfolio_returns`), for both kinds of portfolio. Give it
        with ``holding_bars=1`` to trade slowly towards the newest portfolio instead of holding overlapping cohorts.
        The borrow fee is then charged on the short side actually held; with 1 the quintile spread pays it on a full one.

    Returns
    -------
    FactorZooResult
        ``table`` has, per factor: ``sign``, ``holding_bars``, ``coverage`` (share of test days with a
        portfolio that is still being renewed: a factor whose values end is not held on), ``ic`` and ``ic_t`` (rank correlation with the return over the holding period, in the
        expected direction), ``ann_gross``, ``ann_net``, ``gross_sharpe``, ``net_sharpe``, ``net_t``
        (Newey-West), ``ann_turnover``, ``breakeven_bps``, ``alpha_ann`` and ``alpha_t`` against the
        controls, ``psr``, ``dsr``, ``p_romano_wolf``, ``q_bhy``, ``positive_periods`` and ``verdict``:

        ``holds``
            net return positive, q-value at or below ``fdr`` and an alpha t-statistic of at least 2.
        ``holds, explained by the controls``
            the same without the alpha.
        ``significant alone, not after correction``
            net t-statistic of at least 2, which one test in twenty reaches by luck.
        ``positive, not significant`` / ``fails``
            net return above / at or below zero.
    """
    if not isinstance(factors, pd.DataFrame) or factors.shape[1] == 0:
        raise ValueError("factors must be a DataFrame with one column per factor.")
    if not isinstance(factors.index, pd.MultiIndex):
        raise ValueError("factors must be indexed by (date, asset).")
    if not 0.0 < float(fdr) < 1.0:
        raise ValueError("fdr must be between 0 and 1.")
    names = [str(c) for c in factors.columns]
    cat_signs, cat_holds, cat_ties, cat_labels = _catalogue_defaults(names)
    sign_of = {**{n: 1 for n in names}, **cat_signs, **{k: int(v) for k, v in (signs or {}).items()}}
    if any(v not in (-1, 1) for v in sign_of.values()):
        raise ValueError("signs must be +1 or -1.")
    if isinstance(holding_bars, Mapping):
        hold_of = {**{n: 21 for n in names}, **cat_holds, **{k: int(v) for k, v in holding_bars.items()}}
    else:
        hold_of = {**{n: 21 for n in names}, **cat_holds} if holding_bars is None else {n: int(holding_bars) for n in names}
    ties = set(discrete) if discrete is not None else {n for n, flag in cat_ties.items() if flag}
    reg = registry if registry is not None else TrialRegistry(ann_factor=ann_factor)

    all_dates = returns.index.get_level_values(0).unique().sort_values()
    first = pd.Timestamp(start) if start is not None else all_dates[0]
    last = pd.Timestamp(end) if end is not None else all_dates[-1]
    window = all_dates[(all_dates >= first) & (all_dates <= last)]
    if len(window) < 30:
        raise ValueError("The test window has fewer than 30 dates.")
    if universe is None:
        keep = None
    else:
        u_al = universe.reindex(factors.index)
        keep = u_al.where(u_al.notna(), False).astype(bool).to_numpy()
    cost_text = f"{float(cost_bps):g} bps" if np.isscalar(cost_bps) else "per asset and date"

    forecasts = None if risk_model is None else _Snapshots.of(risk_model)   # read once, used by every factor
    if forecasts is not None:
        holds = list(hold_of.values())
        _check_event_horizon(forecasts, max(sorted(set(holds)), key=holds.count), "the holding period of most factors")
    slow = float(trade_rate) != 1.0
    never, lapsed = [], {}
    gross, net, net_active, gross_active, rows = {}, {}, {}, {}, {}
    for name in names:
        sign, hold = sign_of[name], hold_of[name]
        values = factors[name].astype("float64") * sign
        if keep is not None:
            values = values.where(keep)
        weighting = "hedged" if risk_model is not None else "rank" if name in ties else "equal"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            given = _dates_with_values(values, 1 if risk_model is not None else quantiles if weighting == "equal" else 2)
            formed = given
            if risk_model is None and slow:                         # the short side varies: its fee is in the net return
                weights = factor_portfolio_weights(values, quantiles=quantiles, weighting=weighting, holding_period=hold, lag=lag)
                res = net_portfolio_returns(weights[weights.index.isin(all_dates)], returns, cost_bps=cost_bps,
                                            borrow_bps=float(borrow_bps), ann_factor=ann_factor, delisting_return=delisting_return,
                                            trade_rate=trade_rate)
                fee = 0.0
            elif risk_model is None:
                res = net_factor_returns(values, returns, quantiles=quantiles, cost_bps=cost_bps, holding_period=hold,
                                         weighting=weighting, lag=lag, ann_factor=ann_factor, delisting_return=delisting_return)
                fee = float(borrow_bps) / 1e4 / ann_factor
            else:                                                   # the short side varies: its fee is in the net return
                weights = hedged_portfolio_weights(values, forecasts, hedge=hedge, target_vol=target_vol, ann_factor=ann_factor,
                                                   transform="rank", min_assets=min_assets)
                formed = weights.index[weights.notna().any(axis=1)]
                if not len(formed):
                    never.append(name)
                res = net_portfolio_returns(weights, returns, cost_bps=cost_bps, holding_period=hold, lag=lag,
                                            borrow_bps=float(borrow_bps), ann_factor=ann_factor, delisting_return=delisting_return,
                                            trade_rate=trade_rate)
                fee = 0.0
        # a book nobody renews is not a test of the factor; one that trades slowly lives on its older targets for longer
        fresh, passed_over = _fresh(formed, given, res["gross_series"].index, hold, lag, per_date=risk_model is None,
                                    at_least=round(1.0 / float(trade_rate)))
        left = int((res["gross_series"].reindex(window).notna() & passed_over.reindex(window)).sum())
        if left:
            lapsed[name] = left
        res["gross_series"] = res["gross_series"].where(fresh)
        g = res["gross_series"].reindex(window)
        invested = g.notna()
        n_net = (res["net_series"].reindex(window) - fee).where(invested)
        turnover = res["turnover_series"].reindex(window)
        gross_active[name], net_active[name] = g, n_net
        gross[name], net[name] = g.fillna(0.0), n_net.fillna(0.0)
        g_live, n_live = g[invested], n_net[invested]
        mean_to = float(turnover.dropna().mean()) if turnover.notna().any() else np.nan

        def _sharpe(x: pd.Series) -> float:
            sd = float(x.std(ddof=1)) if len(x) > 1 else 0.0
            return float(x.mean() / sd * np.sqrt(ann_factor)) if sd > 0.0 else np.nan

        rows[name] = {
            "sign": sign, "holding_bars": hold, "weighting": f"top-bottom 1/{quantiles}" if weighting == "equal" else weighting,
            "coverage": float(invested.mean()),
            "ann_gross": float(g_live.mean() * ann_factor) if len(g_live) else np.nan,
            "ann_net": float(n_live.mean() * ann_factor) if len(n_live) else np.nan,
            "gross_sharpe": _sharpe(gross[name]), "net_sharpe": _sharpe(net[name]),
            "net_t": _nw_t(net[name].to_numpy(dtype=float)),
            "ann_turnover": mean_to * ann_factor if np.isfinite(mean_to) else np.nan,
            "breakeven_bps": float(g_live.mean() / mean_to * 1e4) if len(g_live) and np.isfinite(mean_to) and mean_to > 0 else np.nan,
        }
        params = {"sign": sign, "holding_bars": hold, "weighting": weighting, "quantiles": int(quantiles), "lag": int(lag),
                  "cost": cost_text, "borrow_bps": float(borrow_bps), "window": [str(window[0].date()), str(window[-1].date())],
                  **dict(trial_params or {})}
        if float(trade_rate) != 1.0:                                # trials logged before the option keep their identity
            params["trade_rate"] = float(trade_rate)
        if risk_model is not None:
            params.pop("quantiles")                                 # plays no part: it must not make a second trial
            params.update({"hedge": "none" if hedge is None else hedge if isinstance(hedge, str) else list(hedge),
                           "target_vol": float(target_vol), "min_assets": int(min_assets)})
        tags = [str(t) for t in (cat_labels.loc[name].tolist() if name in cat_labels.index else [])]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            rows[name]["trial_id"] = reg.log(net[name], name=name, params=params, tags=tags)

    if never:
        warnings.warn(f"evaluate_factor_zoo: {len(never)} factors never form a hedged portfolio and are judged on returns of zero "
                      f"({', '.join(never[:5])}{', ...' if len(never) > 5 else ''}). Either the risk model "
                      f"covers fewer than min_assets={int(min_assets)} of their stocks, or a factor to hedge has no exposures, or the hedge "
                      "factors explain them completely.", RuntimeWarning, stacklevel=2)
    if lapsed:
        worst = max(lapsed, key=lapsed.get)
        warnings.warn(f"evaluate_factor_zoo: {len(lapsed)} factors have values on days for which no hedged portfolio was formed again (at most "
                      f"{lapsed[worst]} days, {worst}): the risk model has no row for them, or covers too few of the stocks. These days count "
                      "as not invested.", RuntimeWarning, stacklevel=2)

    net_frame, gross_frame = pd.DataFrame(net, index=window), pd.DataFrame(gross, index=window)
    gross_active_frame = pd.DataFrame(gross_active, index=window)

    # ---- information coefficient over each factor's own holding period, in the expected direction
    in_window = (factors.index.get_level_values(0) >= window[0]) & (factors.index.get_level_values(0) <= window[-1])
    for hold in sorted(set(hold_of.values())):
        group = [n for n in names if hold_of[n] == hold]
        ahead = forward_returns(returns, hold).reindex(factors.index)
        block = factors.loc[in_window, group].astype("float64") * pd.Series({n: sign_of[n] for n in group})
        if keep is not None:
            block = block.where(pd.Series(keep[in_window], index=block.index), axis=0)
        ic = cross_sectional_ic(block, ahead[in_window])
        for name in group:
            series = ic[name].dropna().to_numpy(dtype=float)
            rows[name]["ic"] = float(series.mean()) if len(series) else np.nan
            rows[name]["ic_t"] = _nw_t(series, lags=hold - 1)

    # ---- what each factor adds to the controls (evaluated strictly on active invested dates)
    control_names = [c for c in (controls or []) if c in names]
    market_series = None if market is None else market.reindex(window).rename("__market")
    for name in names:
        others = [c for c in control_names if c != name]
        parts = ([market_series] if market_series is not None else []) + ([gross_active_frame[others]] if others else [])
        if parts:
            rows[name].update(spanning_alpha(net_active[name], pd.concat(parts, axis=1), ann_factor=ann_factor))
        else:
            rows[name].update({"alpha_ann": np.nan, "alpha_t": np.nan, "r2": np.nan})

    # ---- judged against everything in the registry
    draws = bootstrap_draws(len(reg), fdr) if n_boot is None else int(n_boot)
    floor = bhy_floor(len(reg), draws)
    if floor > fdr:
        warnings.warn(f"evaluate_factor_zoo: with {len(reg)} trials and n_boot={draws} the smallest possible q-value is "
                      f"{floor:.2f}, above fdr={fdr:g}: no factor can be reported as holding. Use at least "
                      f"n_boot={bootstrap_draws(len(reg), fdr, margin=1.0)}.", RuntimeWarning, stacklevel=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        summary = reg.summary(n_boot=draws, random_state=random_state)
    for name in names:
        tid = rows[name].pop("trial_id")
        for column, source in (("psr", "psr"), ("dsr", "dsr"), ("p_romano_wolf", "p_val_romano_wolf"), ("q_bhy", "q_val_bhy_hlz")):
            rows[name][column] = float(summary.loc[tid, source]) if tid in summary.index and source in summary.columns else np.nan

    # ---- by period
    spans = {"all": (window[0], window[-1]), **{k: v for k, v in (periods or {}).items()}}
    by_period = pd.DataFrame(index=names, columns=list(spans), dtype="float64")
    for label, (lo, hi) in spans.items():
        lo = window[0] if lo is None else pd.Timestamp(lo)
        hi = window[-1] if hi is None else pd.Timestamp(hi)
        part = net_frame.loc[(net_frame.index >= lo) & (net_frame.index <= hi)]
        if len(part) < 5:
            continue
        sd = part.std(ddof=1)
        by_period[label] = (part.mean() / sd.where(sd > 0.0) * np.sqrt(ann_factor)).reindex(names)
    period_cols = [c for c in by_period.columns if c != "all" and by_period[c].notna().any()]

    table = pd.DataFrame(rows).T
    numeric = [c for c in table.columns if c != "weighting"]
    table[numeric] = table[numeric].apply(pd.to_numeric, errors="coerce")
    if period_cols:
        positive = (by_period[period_cols] > 0.0).sum(axis=1)
        table["positive_periods"] = [f"{int(positive[n])}/{len(period_cols)}" for n in table.index]
    extra = labels if labels is not None else cat_labels
    if extra is not None and len(extra):
        table = extra.reindex(table.index).join(table)

    def _verdict(row: pd.Series) -> str:
        if not np.isfinite(row["ann_net"]) or row["ann_net"] <= 0.0:
            return VERDICTS[4]
        if np.isfinite(row["q_bhy"]) and row["q_bhy"] <= fdr:
            beyond = (not control_names and market_series is None) or (np.isfinite(row["alpha_t"]) and row["alpha_t"] >= 2.0)
            return VERDICTS[0] if beyond else VERDICTS[1]
        if np.isfinite(row["net_t"]) and row["net_t"] >= 2.0:
            return VERDICTS[2]
        return VERDICTS[3]

    table["verdict"] = table.apply(_verdict, axis=1)
    table = table.sort_values("net_sharpe", ascending=False, kind="stable")
    table.index.name = "factor"
    years = len(window) / float(ann_factor)
    settings = {
        "start": window[0], "end": window[-1], "n_dates": int(len(window)), "years": years, "n_factors": len(names),
        "n_trials_registry": int(len(reg)), "n_effective": summary.attrs.get("n_effective"),
        "expected_max_sharpe": summary.attrs.get("expected_max_sharpe"), "pbo": summary.attrs.get("pbo"),
        "cost": cost_text, "borrow_bps": float(borrow_bps), "quantiles": int(quantiles), "lag": int(lag), "fdr": float(fdr),
        "portfolio": "quantiles" if risk_model is None else "hedged", "trade_rate": float(trade_rate),
        "controls": control_names, "sharpe_for_t3": 3.0 / np.sqrt(years), "n_boot": draws, "q_floor": floor,
    }
    return FactorZooResult(table=table, by_period=by_period.reindex(table.index), net_returns=net_frame,
                           gross_returns=gross_frame, registry=reg, settings=settings)
